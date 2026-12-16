"""Single image: the grid angle relative to the chord, from one photo on its own."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import spots as sp
from .geometry import Calibration, Fit, Model
from .io import load
from .reference import Targets


@dataclass
class Options:
    """Choices in the single-image measurement (defaults are the recommended ones)."""

    # Saturated spots are teardrop-shaped with a clipped core; a Gaussian fit to the unclipped pixels lands on the
    # tail or halo edge (up to ~12 px off). The clipped core's centroid sits in the head of the drop, and fits the
    # model as well as unclipped spots do (1.2 vs 1.5 px rms on 12-10), so all spots get equal weight.
    positions: str = "core"  # see spots.observations
    weights: str = "saturation"
    sigma: tuple = (1.0, 1.0)  # (unclipped, clipped) position errors, px
    max_clip: int | None = None
    channel: str = "green"
    # multiple images: an outer order is compared when found in at least this share of the good photos (v0.1.3: 1.0)
    order_share: float = 0.8
    # multiple images: does the "spots saturated" flag alone drop a photo from the order choice, zero and means?
    # (v0.1.3: True; the clipped-core centroids are accepted, and on 12-11 nearly every photo is saturated)
    saturated_excludes: bool = False
    # multiple images: image rotation -> grid rotation through the model's curve ("model"; exact at large rotations)
    # or the small-angle factor ("linear", v0.1.3; off by ~1 % of the rotation at 15-20 deg on 12-11)
    conversion: str = "model"
    # multiple images: which photos enter the order choice, the zero and the setting means. "unflagged" (v0.1.3):
    # photos with a blocking flag (poor fit, weak spectrum, single/multiple disagreement) are left out, all photos
    # only for settings with no unflagged one. "all": every photo with a measurable rotation, flags kept as labels
    # (no frame selection; bad photos show up as scatter and in the "flagged photos" budget term).
    photo_use: str = "unflagged"
    # multiple images: photo-to-photo error of a rotation. "pooled" (v0.1.3): one scatter pooled over all settings.
    # "per_setting": each setting's own scatter (3+ photos), sqrt(s_L^2/n_L + s_ref^2/n_ref); settings with fewer
    # photos use the scatter pooled over the 3+ ones, so one setting with internal motion (e.g. two photos at two
    # positions) does not inflate every other setting's error.
    scatter: str = "pooled"
    # multiple images: the reference photo (registration, order choice, conversion). "given": the calibration's
    # reference photo (or the first photo). "best": the photo of the first setting with the most numbered orders
    # (ties: the lower fit rms), so a weak or disturbed first frame does not become everyone's reference.
    reference: str = "given"
    # multiple images: also compare every setting with every other one ("network"): each setting in turn is the
    # reference (its best photo; registrations re-based, no new registration), and the setting angles are a
    # least-squares fit to all the pairwise rotations. Less dependent on one reference setting's photos, and the
    # pairs must close (A->B + B->C = A->C), a check of the photo errors and of the conversion curve.
    network: bool = False
    # multiple images: single-image fits of every registered photo on its spots moved into the reference photo's
    # pixels (the calibration's pose is the reference's, and pixel targets are the reference's pixels). Photos from a
    # moved camera always are; this also does it for small camera rotations (12-11 cam2 7917: a roll moved its
    # single-image angle by ~0.4 deg). Off by default (v0.1.x single-image values unchanged).
    singles_in_reference: bool = False
    # v0.1.5: drop spots whose residual LENGTH |model - spot| (2-D, px) exceeds reject_sigma x 1.4826 x the median
    # residual length (at least 1 px). Not a per-axis MAD sigma: for Gaussian residuals of per-axis sigma s the median
    # length is 1.18 s, so the scale is 1.75 s and reject_sigma = 5 cuts at ~8.7 s per axis.
    # refit, repeat (a mis-numbered spot or tape/edge picked up as a spot). None: keep every numbered spot (v0.1.x).
    reject_sigma: float | None = None
    # v0.1.5: add the photo's own fit error of psi as a "Spot pattern" budget term of absolute angles: the spot
    # residuals largely repeat from photo to photo (spot shapes, the screen), so this part does not average down
    # over photos (an upper bound: the photo-to-photo part does). Off: v0.1.x budget.
    spot_term: bool = False


@dataclass
class SingleResult:
    """One photo measured on its own: grid angle vs the chord (deg) with its fit error, the model fit,
    the orders and positions used, the fitted geometry, target separation, saturated-spot count and flags."""

    photo: str
    theta_deg: float  # grid angle vs the chord (see README for the convention)
    stat_err_deg: float  # fit uncertainty of this photo (the pooled photo scatter is usually larger)
    fit: Fit
    orders: np.ndarray
    pix: np.ndarray
    sigma: np.ndarray
    describe: dict
    target_separation_m: float
    n_saturated: int
    flags: list = field(default_factory=list)
    spots: sp.Spots | None = None

    @property
    def rms_px(self) -> float:
        """RMS of the fit residuals (px)."""
        return float(np.sqrt(np.mean(self.fit.resid_px**2)))


FLAG_LIMITS = dict(min_orders=15, max_rms_px=3.0, max_saturated_fraction=0.75)


def quality_flags(fit: Fit, orders, n_saturated: int, limits: dict = FLAG_LIMITS) -> list:
    """Problems visible in one photo alone (comparisons with other photos are flagged in the multiple-image step)."""
    flags = []
    if not fit.success:
        flags.append("model fit did not converge")
    if len(orders) < limits["min_orders"]:
        flags.append(f"only {len(orders)} orders found")
    rms = float(np.sqrt(np.mean(fit.resid_px**2)))
    if rms > limits["max_rms_px"]:
        flags.append(f"poor model fit ({rms:.1f} px rms)")
    if n_saturated > limits["max_saturated_fraction"] * len(orders):
        flags.append(f"{n_saturated} of {len(orders)} spots saturated: lower the exposure")
    return flags


def measure_spots(
    spots: sp.Spots,
    targets: Targets,
    cal: Calibration,
    *,
    options: Options = Options(),
    model: Model | None = None,
    start=None,
    photo: str = "",
) -> SingleResult:
    """Fit the model to a spot table and measure the angle vs the chord."""
    model = Model(cal) if model is None else model
    m = sp.index_orders(spots.x, spots.x0)
    orders, pix, sig, anchor = sp.observations(
        spots, m, positions=options.positions, weights=options.weights, sigma=options.sigma, max_clip=options.max_clip
    )
    start = cal.start if start is None else start
    if start is None:
        raise ValueError("no start parameters: calibrate on a reference photo first (Calibration.start)")
    fit = model.fit(orders, pix, sig, anchor, start)
    if options.reject_sigma:
        keep = np.ones(len(orders), bool)
        for _ in range(5):
            r = np.linalg.norm(model.predict(fit.params, orders, anchor) - pix, axis=1)
            new = r < max(options.reject_sigma * 1.4826 * float(np.median(r[keep])), 1.0)
            if new.sum() < 8 or (new == keep).all():
                break
            keep = new
            fit = model.fit(orders[keep], pix[keep], sig[keep], anchor, start)
        orders, pix, sig = orders[keep], pix[keep], sig[keep]
    theta = model.angle_vs_direction(fit.params, anchor, targets.direction(model))
    used = (m != sp.NONE) & np.isin(m, orders)
    flags = quality_flags(fit, orders, int((spots.n_clip[used] > 0).sum()))
    return SingleResult(
        photo=photo,
        theta_deg=theta,
        stat_err_deg=fit.psi_err_deg,
        fit=fit,
        orders=orders,
        pix=pix,
        sigma=sig,
        describe=model.describe(fit.params, anchor),
        target_separation_m=targets.separation_m(model),
        n_saturated=int((spots.n_clip[used] > 0).sum()),
        flags=flags,
        spots=spots,
    )


def measure(
    path, targets: Targets, cal: Calibration, *, options: Options = Options(), model: Model | None = None, start=None
) -> SingleResult:
    """One photo end to end: load, find and fit the spots, number the orders, fit the model, angle vs the chord."""
    photo = load(path, full_size=cal.size)
    spots = sp.detect(photo, options.channel)
    res = measure_spots(spots, targets, cal, options=options, model=model, start=start, photo=photo.name)
    if photo.resaved:
        res.flags.append("re-saved at lower resolution")
    res.spots = spots
    return res


def geometry_budget(
    spots: sp.Spots,
    targets: Targets,
    cal: Calibration,
    result: SingleResult,
    *,
    options: Options = Options(),
    target_depth_mm: float | None = None,
) -> dict:
    """Geometry systematics on the angle vs the chord: refit the photo under each variation of the fixed geometry
    (geometry.variants) and take the largest shift of each set; plus the target depth. Returns {term: deg} and the
    quadrature total under "Total".

    With pixel targets the screen distance only sets the scale of the whole scene (image and angle unchanged), so
    "Screen depth" is skipped; and only a depth DIFFERENCE between the two targets turns the chord. Each pixel target's
    depth relative to the screen is uncertain by target_depth_mm (1 sigma, independent), so the difference is
    sqrt(2) target_depth_mm: one target moves half of that in front of the screen, the other half behind.
    With a joint wall fit (cal.wall_err_deg) its measured uncertainty is the "Wall model" term (no focal-length,
    lens or single-board plane variations); with options.spot_term the photo's own psi fit error is the "Spot
    pattern" term (spot residuals repeat from photo to photo).
    Likewise "Target position" (pixel targets with pix_err > 0): each position uncertain by pix_err (1 sigma,
    independent) across the chord, i.e. sqrt(2) pix_err between them: each end moves pix_err / sqrt(2) the
    opposite way, perpendicular to the chord in the image.
    """
    from .geometry import variants

    if target_depth_mm is None:
        target_depth_mm = targets.depth_err_mm if getattr(targets, "depth_err_mm", None) is not None else 30.0
    out = {}
    for name, kws in variants(cal).items():
        if name == "Screen depth" and targets.points_mm is None:
            continue
        shifts = []
        for kw in kws:
            r = measure_spots(spots, targets, cal, options=options, model=Model(cal, **kw), start=result.fit.params)
            shifts.append(abs(r.theta_deg - result.theta_deg))
        out[name] = max(shifts)
    if targets.pix is not None:
        model = Model(cal)
        base = np.broadcast_to(np.asarray(targets.depth_mm, float), (2,))
        shifts = []
        for dz in np.array([-1.0, 1.0]) * target_depth_mm / np.sqrt(2):
            t = Targets.from_pixels(*targets.pix, depth_mm=tuple(base + [dz, -dz]))
            shifts.append(
                abs(
                    model.angle_vs_direction(result.fit.params, result.fit.anchor, t.direction(model))
                    - result.theta_deg
                )
            )
        out["Target depth"] = max(shifts)
        if getattr(targets, "pix_err", 0.0) > 0:
            d = targets.pix[1] - targets.pix[0]
            perp = np.array([-d[1], d[0]]) / np.linalg.norm(d)
            shifts = []
            for s in (-1.0, 1.0):
                e = s * targets.pix_err / np.sqrt(2) * perp
                t = Targets.from_pixels(targets.pix[0] + e, targets.pix[1] - e, depth_mm=targets.depth_mm)
                shifts.append(abs(model.angle_vs_direction(result.fit.params, result.fit.anchor, t.direction(model))
                                  - result.theta_deg))
            out["Target position"] = max(shifts)
    if getattr(cal, "wall_err_deg", None) is not None:  # per chord if the targets carry it, else the calibration's
        w = getattr(targets, "wall_err_deg", None)
        out["Wall model"] = float(w if w is not None else cal.wall_err_deg)
    if options.spot_term:
        out["Spot pattern"] = float(result.stat_err_deg)
    out["Total"] = float(np.sqrt(sum(v**2 for v in out.values())))
    return out
