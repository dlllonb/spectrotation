"""Multiple images: precise photo-to-photo rotations, combined with the single-image angles.

Per photo (against a reference photo):
  rotation in the image: the photo's spots are moved into the reference's pixels with the camera-rotation registration,
  each order is paired with the same order in the reference, and dy = a + t (x - x0) is fitted by plain least squares
  over a FIXED list of outer orders (the same for every photo; no per-photo clipping). image rotation = atan(t).
  grid rotation: image rotation / conversion factor (the model: image rotation per grid rotation, from the reference
  photo's fit).
Combined: every photo's absolute angle is theta_i = Z + delta_i, with the common zero Z = mean over good photos of
  (single-image angle - delta). Cross-check: c_i = single - combined; flagged when |c_i| > 3 sigma_single.
Settings: photos taken at one grid setting are averaged; rotations are given w.r.t. the first setting, each with an
  error budget (see `budget`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import spots as sp
from .geometry import Calibration, Model, variants
from .register import apply_h
from .single import Options, SingleResult, geometry_budget, measure_spots

MIN_ORDERS = 4  # a photo with fewer of the fixed outer orders is not compared (single-image value used)
NET_MAX_REF_DEG = 2.0  # network: settings further than this from the zero are compared, never used as reference
OUTER_PX = 1500.0  # orders at least this far from the 0th (in the reference) are used for the rotation


# ================================================================== pairs and the rotation estimator
def order_table(spots: sp.Spots, positions: str = "fit"):
    """{m: (x, y, clipped)} for every numbered spot."""
    m = sp.index_orders(spots.x, spots.x0)
    x, y = spots.x.copy(), spots.y.copy()
    if positions == "core":
        c = np.isfinite(spots.x_core)
        x[c], y[c] = spots.x_core[c], spots.y_core[c]
    return {int(k): (x[i], y[i], spots.n_clip[i] > 0) for i, k in enumerate(m) if k != sp.NONE}


def map_spots(spots: sp.Spots, H) -> sp.Spots:
    """A spot table moved into another photo's pixels by the homography H (positions, cores and the 0th; widths
    kept)."""
    from dataclasses import replace as _replace

    xy = apply_h(H, np.c_[spots.x, spots.y])
    core = np.c_[spots.x_core, spots.y_core]
    ok = np.all(np.isfinite(core), 1)
    xc = np.full(len(spots), np.nan)
    yc = np.full(len(spots), np.nan)
    if ok.any():
        q = apply_h(H, core[ok])
        xc[ok], yc[ok] = q[:, 0], q[:, 1]
    z = apply_h(H, [spots.x0, spots.y0])[0]
    order = np.argsort(xy[:, 0])
    pick = lambda a: np.asarray(a)[order]  # noqa: E731
    return _replace(spots, x=xy[order, 0], y=xy[order, 1], amp=pick(spots.amp), sig_x=pick(spots.sig_x),
                    sig_y=pick(spots.sig_y), n_clip=pick(spots.n_clip), rms=pick(spots.rms), x_core=xc[order],
                    y_core=yc[order], x0=float(z[0]), y0=float(z[1]))


def pairs(tab, ref_tab, H):
    """{m: (x_ref, dy)}: the photo's spot moved into the reference's pixels, minus the reference spot (none for an
    unregistered photo)."""
    out = {}
    if not np.all(np.isfinite(H)):
        return out
    for k, (x, y, clip) in tab.items():
        if k in ref_tab:
            q = apply_h(H, [x, y])[0]
            out[k] = (ref_tab[k][0], q[1] - ref_tab[k][1], clip or ref_tab[k][2])
    return out


def plain_fit(X, dY, x0):
    """Least-squares line dY = a + t (X - x0). Returns (asin t in deg, its error in deg, coefficients). A rotation by
    theta about the 0th moves a spot at distance X - x0 by sin(theta) (X - x0) across the row: asin, not atan."""
    A = np.c_[X - x0, np.ones(len(X))]
    c, *_ = np.linalg.lstsq(A, dY, rcond=None)
    r = dY - A @ c
    cov = np.linalg.inv(A.T @ A) * (r @ r) / max(len(X) - 2, 1)
    t = float(np.clip(c[0], -0.999, 0.999))
    return float(np.degrees(np.arcsin(t))), float(np.degrees(np.sqrt(cov[0, 0]) / np.sqrt(1 - t * t))), c


def clipped_fit(X, dY, x0):
    """As plain_fit with iterative 3-sigma clipping (a variant for the centroid-method term); deg."""
    use = np.ones(len(X), bool)
    for _ in range(6):
        c = np.polyfit(X[use] - x0, dY[use], 1)
        r = dY - np.polyval(c, X - x0)
        use = np.abs(r) < max(3 * 1.4826 * np.median(np.abs(r[use])), 0.1)
    return float(np.degrees(np.arcsin(np.clip(c[0], -0.999, 0.999))))


def outer(ref_tab, x0, outer_px=OUTER_PX, reach_share=0.5, min_per_side=2):
    """Is each reference order "outer"? At least outer_px from the 0th; on a side with fewer than min_per_side such
    orders (the 0th near one edge of the frame) the limit drops to reach_share of that side's reach."""
    d = {k: v[0] - x0 for k, v in ref_tab.items()}
    lim = {}
    for sgn in (-1, 1):
        side = [sgn * v for v in d.values() if sgn * v > 0]
        lim[sgn] = outer_px
        if sum(v >= outer_px for v in side) < min_per_side:
            lim[sgn] = min(outer_px, reach_share * max(side, default=0.0))
    return {k: abs(v) >= lim[1 if v > 0 else -1] and v != 0 for k, v in d.items()}


def choose_orders(pair_sets, ref_tab, x0, outer_px=OUTER_PX, min_share=0.8):
    """Outer orders present in at least min_share of the photos (a photo missing one is still compared over the rest);
    orders whose scatter about the per-photo line is > 2x the median dropped."""
    out = outer(ref_tab, x0, outer_px)
    ms = sorted(k for k in ref_tab if out[k] and sum(k in p for p in pair_sets) >= min_share * len(pair_sets))
    if len(ms) < 4:
        raise RuntimeError(f"fewer than 4 outer orders found in {min_share:.0%} of the photos")
    X = np.array([ref_tab[k][0] for k in ms])
    R = []
    for p in pair_sets:
        have = np.array([k in p for k in ms])
        if have.sum() < 4:
            continue
        y = np.array([p[k][1] if k in p else np.nan for k in ms])
        c = np.polyfit(X[have] - x0, y[have], 1)
        R.append(y - np.polyval(c, X - x0))
    rms = np.sqrt(np.nanmean(np.square(R), 0))
    return [k for k, r in zip(ms, rms) if r < 2 * np.median(rms)]


def rotation(p, orders, ref_tab, x0):
    """Image rotation (deg) of one photo from its pairs over the fixed order list, with the variants."""
    ms = [k for k in orders if k in p]
    X = np.array([ref_tab[k][0] for k in ms])
    dY = np.array([p[k][1] for k in ms])
    if len(ms) < MIN_ORDERS or not ((X < x0).any() and (X > x0).any()):
        nan = float("nan")  # too few orders (or one side missing) for a meaningful line: not compared
        return dict(rot=nan, err=nan, n=len(ms), jackknife=[], left=nan, right=nan, unclipped=nan, clipped_fit=nan)
    rot, err, c = plain_fit(X, dY, x0)
    out = dict(
        rot=rot,
        err=err,
        n=len(ms),
        jackknife=[plain_fit(np.delete(X, i), np.delete(dY, i), x0)[0] for i in range(len(ms))],
    )
    for side, sel in (("left", X < x0), ("right", X > x0)):
        u, w = X[sel] - x0, dY[sel] - c[1]
        out[side] = float(np.degrees(np.arcsin(np.clip((u @ w) / (u @ u), -0.999, 0.999)))) if sel.any() else rot
    free = np.array([not p[k][2] for k in ms])
    out["unclipped"] = plain_fit(X[free], dY[free], x0)[0] if free.sum() >= 4 else rot
    out_ = outer(ref_tab, x0)
    allk = sorted(k for k in p if out_.get(k, False))
    out["clipped_fit"] = clipped_fit(np.array([ref_tab[k][0] for k in allk]), np.array([p[k][1] for k in allk]), x0)
    return out


# ================================================================== conversion factor
def conversion(cal: Calibration, ref: SingleResult, ref_spots: sp.Spots, options: Options):
    """Image rotation per grid rotation at the reference photo, and its geometry systematic (pairs of variants)."""

    def factor(model, params, anchor):
        return model.image_rotation(params, anchor, ref.orders, 0.25, OUTER_PX) / 0.25

    f0 = factor(Model(cal), ref.fit.params, ref.fit.anchor)
    contrib = {}
    for name, kws in variants(cal).items():
        shifts = []
        for kw in kws:
            M = Model(cal, **kw)
            r = measure_spots(ref_spots, _NoTargets(), cal, options=options, model=M, start=ref.fit.params)
            shifts.append(abs(factor(M, r.fit.params, r.fit.anchor) - f0))
        contrib[name] = max(shifts)
    return f0, float(np.sqrt(sum(v**2 for v in contrib.values()))), contrib


def conversion_curve(cal: Calibration, ref: SingleResult, orders, x0, span_deg=35.0, step_deg=0.5):
    """Image rotation (the multiple-image estimator: asin of the slope over the chosen outer orders, in the
    reference's pixels) for grid rotations from -span to +span, from the reference photo's fitted model.
    Returns (grid deg, image deg); monotonic over the span for any sensible geometry."""
    M = Model(cal)
    p, anc = ref.fit.params, ref.fit.anchor
    ms = np.array(sorted(orders), float)
    a = M.predict(p, ms, anc)
    z = M.predict(p, [0], anc)[0, 0]
    phis = np.arange(-span_deg, span_deg + step_deg / 2, step_deg)
    rots = []
    for ph in phis:
        b = M.predict(p, ms, anc, dpsi=np.radians(ph))
        X, dY = a[:, 0] - z, b[:, 1] - a[:, 1]
        c = np.linalg.lstsq(np.c_[X, np.ones(len(X))], dY, rcond=None)[0]
        rots.append(np.degrees(np.arcsin(np.clip(c[0], -0.999, 0.999))))
    return phis, np.array(rots)


class _Converter:
    """Image rotation -> grid rotation: linear (1/F, v0.1.3) or through the model's curve (large rotations)."""

    def __init__(self, F, curve=None):
        self.F, self.curve = F, curve
        if curve is not None and not np.all(np.diff(curve[1]) > 0) and not np.all(np.diff(curve[1]) < 0):
            self.curve = None  # not monotonic: fall back to the linear factor

    def __call__(self, rot):
        if self.curve is None or not np.isfinite(rot):
            return rot / self.F
        phis, rots = self.curve
        o = np.argsort(rots)
        return float(np.interp(rot, rots[o], phis[o]))

    def slope(self, rot):
        """Local image rotation per grid rotation at this image rotation (scales the error terms)."""
        if self.curve is None or not np.isfinite(rot):
            return self.F
        phis, rots = self.curve
        g = self(rot)
        return float(np.interp(g, phis, np.gradient(rots, phis)))


class _NoTargets:
    """Stand-in when only the model fit is needed."""

    pix = None
    points_mm = None

    def direction(self, model):
        return model.h

    def separation_m(self, model):
        return float("nan")


# ================================================================== the session
@dataclass
class MultiResult:
    """Several photos combined. photos: per photo the setting, single-image and combined angles, relative
    angle, cross-check, flags; settings: per setting the mean angle and the rotation w.r.t. the first setting with
    its error budget; factor: image rotation per grid rotation; zero: the common zero Z."""

    reference: str
    factor: float
    factor_sys: float
    orders: list
    photos: dict  # name -> dict(setting, single, delta, combined, crosscheck, flags, lit, rot...)
    settings: dict  # label -> dict(theta, theta_err, n, rotation, rotation_err, budget)
    zero: float
    zero_err: float
    sigma_single: float
    sigma_rot_image: float
    geometry: dict
    notes: list = field(default_factory=list)
    network: dict | None = None  # Options.network: setting angles from all pairs, the pairs and their closure


def _pooled(values_by_group, min_n=2):
    r, k = [], 0
    for v in values_by_group:
        if len(v) >= max(min_n, 2):
            r += list(np.array(v) - np.mean(v))
            k += 1
    return float(np.sqrt(np.sum(np.square(r)) / (len(r) - k))) if k else float("nan")


def _reg_info(r) -> dict | None:
    """A photo's registration quality for results.json: patches kept, rms (px) of its model, moved."""
    if r is None:
        return None
    rms = r.rms_rot if np.isfinite(r.rms_rot) else r.rms_h
    return dict(patches=int(r.n_patches), rms_px=float(rms) if np.isfinite(rms) else None,
                moved=bool(getattr(r, "moved", False)))


def analyse(
    names,
    settings,
    spots,
    regs: dict,
    singles: dict,
    cal: Calibration,
    targets,
    *,
    reference=None,
    lit=None,
    resaved=None,
    options: Options = Options(),
    crosscheck_sigma: float = 3.0,
    geometry: bool = True,
) -> MultiResult:
    """Combine photos. names: photo names in order; settings: name -> setting label (first label = zero);
    spots / regs / singles: per photo; targets: the reference photo's Targets (for the geometry budget)."""
    lit = lit or {n: False for n in names}
    resaved = resaved or {n: False for n in names}
    ref = reference or (cal.reference_photo and _stem(cal.reference_photo)) or names[0]
    if ref not in names:
        ref = names[0]
    labels = list(dict.fromkeys(settings[n] for n in names))
    notes = []

    # ---- quality: single-photo flags, re-saved, weak spectrum compared with the other photos
    n_ord = {n: len(singles[n].orders) for n in names}
    flux = {}
    for n in names:
        s = spots[n]
        sel = (s.n_clip == 0) & (np.abs(s.x - s.x0) > 1200)
        flux[n] = float(np.median(2 * np.pi * s.amp[sel] * s.sig_x[sel] * s.sig_y[sel])) if sel.any() else 0.0
    med_o, med_f = np.median(list(n_ord.values())), np.median(list(flux.values()))
    flags = {n: list(singles[n].flags) for n in names}
    mixed = len(set(resaved.values())) > 1  # all photos at one (lower) size is a choice, not a defect
    if not mixed and any(resaved.values()):
        notes.append("all photos below the camera's full resolution")
    for n in names:
        if mixed and resaved[n] and "re-saved at lower resolution" not in flags[n]:
            flags[n].append("re-saved at lower resolution")
        if not mixed and "re-saved at lower resolution" in flags[n]:
            flags[n].remove("re-saved at lower resolution")
        if n in regs and not np.all(np.isfinite(regs[n].H_rot)):
            moved_n = getattr(regs[n], "moved", False)
            flags[n].append("not registered: the camera moved and the wall did not match" if moved_n
                            else f"not registered: only {regs[n].n_patches} wall patches matched")
        if n_ord[n] < 0.8 * med_o or flux[n] < 0.7 * med_f:
            flags[n].append("weak spectrum compared with the other photos")
    # saturated cores are measured by their clipped centroids (accepted): that flag alone does not drop a photo
    def blocking(fl):
        return [f for f in fl if options.saturated_excludes or "saturated" not in f]

    if options.photo_use not in ("unflagged", "all"):
        raise ValueError(f"photo_use must be 'unflagged' or 'all', not {options.photo_use!r}")
    use_all = options.photo_use == "all"
    sel = [n for n in names if not blocking(flags[n])]  # the order choice: which orders to compare, not which photos
    if not sel:
        notes.append("every photo is flagged: all used for the order choice")
        sel = list(names)
    good = list(names) if use_all else sel  # the zero and the single-image scatter
    if ref not in sel:
        notes.append(f"reference photo {ref} is flagged")

    # ---- rotations in the image
    tabs = {n: order_table(spots[n], options.positions) for n in names}
    x0 = spots[ref].x0
    P = {n: pairs(tabs[n], tabs[ref], regs[n].H_rot) for n in names}
    P_h = {n: pairs(tabs[n], tabs[ref], regs[n].H) for n in names}
    orders = choose_orders([P[n] for n in sel], tabs[ref], x0, min_share=options.order_share)
    R = {n: rotation(P[n], orders, tabs[ref], x0) for n in names}
    for n in names:
        R[n]["camera_h"] = rotation(P_h[n], orders, tabs[ref], x0)["rot"]

    # ---- conversion and the combination
    F, F_sys, _ = conversion(cal, singles[ref], spots[ref], options)
    conv = _Converter(F, conversion_curve(cal, singles[ref], orders, x0) if options.conversion == "model" else None)
    if options.conversion == "model" and conv.curve is None:
        notes.append("model conversion curve not monotonic: linear factor used")
    delta = {n: conv(R[n]["rot"]) for n in names}
    # the single-image scatter from the photos that enter the zero (single and multiple-image value both finite): a
    # photo with no multiple-image rotation (e.g. not registered) must not set the zero's error (12-14 cam2 Set 1a)
    zset = [n for n in good if np.isfinite(singles[n].theta_deg - delta[n])] or list(good)
    groups = {L: [n for n in zset if settings[n] == L] for L in labels}
    if options.scatter not in ("pooled", "per_setting"):
        raise ValueError(f"scatter must be 'pooled' or 'per_setting', not {options.scatter!r}")
    min_n = 3 if options.scatter == "per_setting" else 2
    sig1 = _pooled([[singles[n].theta_deg for n in g] for g in groups.values()], min_n)
    if not np.isfinite(sig1) and min_n > 2:
        sig1 = _pooled([[singles[n].theta_deg for n in g] for g in groups.values()])
    if not np.isfinite(sig1):
        sig1 = float(np.median([singles[n].stat_err_deg for n in zset]))
        notes.append("no setting has 2+ good photos: single-image error from the fits")
    # the zero from every photo with both values (a photo without a multiple-image rotation must not make it nan)
    Z = float(np.mean([singles[n].theta_deg - delta[n] for n in good if np.isfinite(singles[n].theta_deg - delta[n])]))
    photos = {}
    for n in names:
        f = list(flags[n])
        if np.isfinite(delta[n]):
            comb = Z + delta[n]
            c = singles[n].theta_deg - comb
            if abs(c) > crosscheck_sigma * sig1:
                f.append("single and multiple-image values disagree")
        else:
            comb, c = singles[n].theta_deg, float("nan")
            f.append("too few outer orders to compare with the reference (single-image value used)")
        photos[n] = dict(
            setting=settings[n],
            single=singles[n].theta_deg,
            single_err=singles[n].stat_err_deg,
            delta=delta[n],
            combined=comb,
            crosscheck=c,
            flags=f,
            lit=bool(lit[n]),
            image_rot=R[n]["rot"],
            image_rot_err=R[n]["err"],
            registration=_reg_info(regs.get(n)),
        )
    unflagged = [n for n in names if not blocking(photos[n]["flags"]) and np.isfinite(R[n]["rot"])]
    main = [n for n in names if np.isfinite(R[n]["rot"])] if use_all else unflagged
    groups = {L: [n for n in main if settings[n] == L] for L in labels}
    empty = [L for L in labels if not groups[L]]
    if empty:
        notes.append(f"settings with no unflagged photo (all photos used): {empty}")
        for L in empty:
            groups[L] = [n for n in names if settings[n] == L and np.isfinite(R[n]["rot"])]
    sig_rot = _pooled([[R[n]["rot"] for n in g] for g in groups.values()], min_n)
    if not np.isfinite(sig_rot) and min_n > 2:
        sig_rot = _pooled([[R[n]["rot"] for n in g] for g in groups.values()])
    geo = geometry_budget(spots[ref], targets, cal, singles[ref], options=options) if geometry else {"Total": 0.0}
    zero_err = float(np.hypot(sig1 / np.sqrt(len(zset)), geo["Total"]))

    # ---- settings and their budgets
    def means(val, use=None, weights=None):
        out = {}
        for L in labels:
            g = groups[L] if use is None else [n for n in use if settings[n] == L]
            v = np.array([val(n) for n in g])
            w = np.ones(len(v)) if weights is None else np.array([weights(n) for n in g])
            out[L] = float(np.sum(w * v) / np.sum(w)) if len(v) else float("nan")
        return {L: out[L] - out[labels[0]] for L in labels}

    main_rot = means(lambda n: R[n]["rot"])
    sr = sig_rot if np.isfinite(sig_rot) else float(np.median([R[n]["err"] for n in main]))
    if use_all:  # the other way round: how far the unflagged photos alone would move each setting
        allw = means(lambda n: R[n]["rot"], use=unflagged)
        has_unf = {L: any(settings[n] == L for n in unflagged) for L in labels}
        allw = {L: (allw[L] if has_unf[L] and has_unf[labels[0]] else main_rot[L]) for L in labels}
    else:
        allw = means(
            lambda n: R[n]["rot"],
            use=[n for n in names if np.isfinite(R[n]["rot"])],
            weights=lambda n: 1 / (R[n]["err"] ** 2 + sr**2),
        )
    variant = {k: means(lambda n, k=k: R[n][k]) for k in ("unclipped", "clipped_fit", "left", "right", "camera_h")}
    nj = len(orders)
    jk = [
        means(lambda n, i=i: R[n]["jackknife"][i] if len(R[n]["jackknife"]) == nj else R[n]["rot"]) for i in range(nj)
    ]
    lit_off = [
        np.mean([R[n]["rot"] for n in g if lit[n]]) - np.mean([R[n]["rot"] for n in g if not lit[n]])
        for g in groups.values()
        if any(lit[n] for n in g) and not all(lit[n] for n in g)
    ]
    light = float(abs(np.mean(lit_off))) if lit_off else 0.0
    mixed = any(lit[n] for n in main) and not all(lit[n] for n in main)
    out_settings = {}
    n1 = len(groups[labels[0]])

    def sd_of(L):
        v = [R[n]["rot"] for n in groups[L]]
        if len(v) >= 3:
            return float(np.std(v, ddof=1))
        # two photos: their own spread when it is larger than the pooled scatter (12-11 "8A": two photos 0.64 deg
        # apart had been given the pooled 0.002)
        return float(max(sr, np.std(v, ddof=1))) if len(v) == 2 else sr

    def own_sd(L, ns, n1):
        if ns == 0 or n1 == 0:  # a setting without a measurable rotation
            return float("nan")
        return float(np.sqrt(sd_of(L) ** 2 / ns + sd_of(labels[0]) ** 2 / n1))
    for L in labels:
        ns = len(groups[L])
        theta = float(np.mean([photos[n]["combined"] for n in groups[L]]))
        entry = dict(theta=theta, theta_err=float(np.hypot(sig1 / np.sqrt(ns), zero_err)), n=ns, photos=groups[L])
        if L != labels[0]:
            v = main_rot[L]
            b = {
                "Photo-to-photo scatter": own_sd(L, ns, n1)
                if options.scatter == "per_setting"
                else (sr * np.sqrt(1 / ns + 1 / n1))
                if (ns > 1 or n1 > 1 or np.isfinite(sig_rot))
                else sr,
                "Flagged photos (in vs out)": abs(allw[L] - v),
                "Centroid method": max(abs(variant[k][L] - v) for k in ("unclipped", "clipped_fit")),
                "Order selection": float(
                    np.sqrt((nj - 1) / nj * np.sum((np.array([j[L] for j in jk]) - np.mean([j[L] for j in jk])) ** 2))
                ),
                "Left vs right orders": 0.5 * abs(variant["left"][L] - variant["right"][L]),
                "Camera registration": abs(variant["camera_h"][L] - v),
                "Lighting (lit vs unlit)": light if mixed else 0.0,
            }
            Fl = conv.slope(v)
            b = {k: float(x / Fl) for k, x in b.items()}
            b["Image-to-grid conversion"] = float(abs(conv(v)) * F_sys / F)
            b["Total"] = float(np.sqrt(sum(x**2 for x in b.values())))
            # the setting's angle is the zero plus this rotation, so its error carries the rotation's error too
            # (conversion included: it grows with the angle from the reference setting). Quadrature, conservative:
            # the reference's own scatter is in both terms.
            entry.update(rotation=float(conv(v)), rotation_err=b["Total"], budget=b,
                         theta_err=float(np.hypot(entry["theta_err"], b["Total"])))
        else:
            entry.update(rotation=0.0, rotation_err=0.0, budget={})
        out_settings[L] = entry
    return MultiResult(
        reference=ref,
        factor=F,
        factor_sys=F_sys,
        orders=orders,
        photos=photos,
        settings=out_settings,
        zero=Z,
        zero_err=zero_err,
        sigma_single=sig1,
        sigma_rot_image=sig_rot,
        geometry=geo,
        notes=notes,
    )


def _rebase(regs: dict, new_ref: str) -> dict:
    """Registrations into new_ref's pixels: H(n -> new) = H(new -> old)^-1 H(n -> old)."""
    Ri = regs[new_ref]
    out = {}
    for n, r in regs.items():
        H = np.linalg.inv(Ri.H) @ r.H
        Hr = np.linalg.inv(Ri.H_rot) @ r.H_rot
        out[n] = replace(r, H=H / H[2, 2], H_rot=Hr / Hr[2, 2], angles_deg=np.asarray(r.angles_deg) -
                         np.asarray(Ri.angles_deg), focal_ppm=r.focal_ppm - Ri.focal_ppm)
    return out


def solve_network(labels, obs, min_err=1e-4):
    """Setting angles (first label = 0) from pairwise rotations obs = [dict(ref, to, rotation, photo_err)]:
    weighted least squares, rotation = phi[to] - phi[ref].

    Errors: the least-squares covariance, times sqrt(2) (each pair is usually measured in both directions from the
    same photos, which the fit would count as independent), times sqrt(chi2/dof) when the pairs scatter more than
    their errors. Returns (phi, err, residuals in units of photo_err, chi2, dof)."""
    idx = {L: i for i, L in enumerate(labels[1:])}
    A = np.zeros((len(obs), len(idx)))
    y = np.array([o["rotation"] for o in obs], float)
    w = 1 / np.maximum([o["photo_err"] for o in obs], min_err)
    for k, o in enumerate(obs):
        if o["to"] in idx:
            A[k, idx[o["to"]]] += 1
        if o["ref"] in idx:
            A[k, idx[o["ref"]]] -= 1
    Aw, yw = A * w[:, None], y * w
    phi, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    res = yw - Aw @ phi
    chi2, dof = float(res @ res), len(obs) - len(idx)
    cov = np.linalg.pinv(Aw.T @ Aw) * 2 * max(1.0, chi2 / dof if dof > 0 else 1.0)
    full = {labels[0]: 0.0, **{L: float(phi[i]) for L, i in idx.items()}}
    err = {labels[0]: 0.0, **{L: float(np.sqrt(cov[i, i])) for L, i in idx.items()}}
    return full, err, [float(r) for r in res], chi2, dof


def network(names, settings, spots, regs, singles, cal, targets, base: MultiResult, *, lit=None, resaved=None,
            options: Options = Options()) -> dict:
    """Every setting against every other, in IMAGE rotations, all in the reference photo's pixel frame.

    For each setting L within NET_MAX_REF_DEG of the zero in turn (the image-rotation estimator, dy against the
    reference's x, is additive only between near-zero references: with a reference at 8-15 deg the pairs do not
    close, 12-11 chi2 68000 / 16), its best photo (mapped into the reference frame) is the comparison pattern: every
    photo's image rotation from it, over the base result's orders; each pair = setting mean minus L's mean, error from
    the two settings' photo scatter. The setting image angles are a least-squares fit to all pairs (closure tests the
    photo measurement only), then converted once with the base conversion curve. Per setting: the fitted photo error,
    the base result's other photo terms (centroid, orders, registration, ...) and the conversion term."""
    labels = list(dict.fromkeys(settings[n] for n in names))
    ref0 = base.reference
    tabs = {n: order_table(spots[n], options.positions) for n in names}
    x0 = spots[ref0].x0
    orders = base.orders
    groups = {L: [n for n in base.settings[L].get("photos", []) if n in tabs] for L in labels}
    sr = base.sigma_rot_image if np.isfinite(base.sigma_rot_image) else 0.01
    obs, notes = [], []
    for L in labels:
        rL = base.settings[L].get("rotation", 0.0)
        if L != labels[0] and not (np.isfinite(rL) and abs(rL) <= NET_MAX_REF_DEG):
            continue  # the estimator (dy against the reference's x) is additive only for a near-zero reference
        cand = [n for n in (groups[L] or [n for n in names if settings[n] == L]) if np.all(np.isfinite(regs[n].H_rot))]
        if not cand:
            notes.append(f"{L} as reference: no registered photo")
            continue
        refL = ref0 if ref0 in cand else pick_reference(cand, settings, singles)
        H = regs[refL].H_rot
        tabL = {k: (*apply_h(H, [x, y])[0], c) for k, (x, y, c) in tabs[refL].items()}
        rot = {}
        for n in names:
            r = rotation(pairs(tabs[n], tabL, regs[n].H_rot), orders, tabL, x0)["rot"]
            if np.isfinite(r):
                rot[n] = r
        v = {M: np.array([rot[n] for n in groups[M] if n in rot]) for M in labels}
        if len(v[L]) == 0:
            notes.append(f"{L} as reference: no photo of it measurable")
            continue

        def sd(a):
            return float(np.std(a, ddof=1)) if len(a) >= 3 else sr

        for M in labels:
            if M == L or len(v[M]) == 0:
                continue
            e = float(np.sqrt(sd(v[M]) ** 2 / len(v[M]) + sd(v[L]) ** 2 / len(v[L])))
            obs.append(dict(ref=L, to=M, rotation=float(v[M].mean() - v[L].mean()), photo_err=e,
                            reference_photo=refL, n_to=len(v[M]), n_ref=len(v[L])))
    present = [L for L in labels if any(o["to"] == L or o["ref"] == L for o in obs)]
    if labels[0] not in present or len(present) < 2:
        return dict(settings={}, observations=obs, chi2=float("nan"), dof=0, notes=notes + ["no network"])
    th, eth, r, chi2, dof = solve_network(present, obs)
    for o, x in zip(obs, r):
        o["residual_sigma"] = x
    curve = conversion_curve(cal, singles[ref0], orders, x0) if options.conversion == "model" else None
    conv = _Converter(base.factor, curve)
    rel = base.factor_sys / base.factor
    out = {}
    for L in present:
        phi = float(conv(th[L]))
        pe = float(eth[L] / conv.slope(th[L])) if L != labels[0] else 0.0
        b = base.settings[L].get("budget", {})
        other = [b.get(k, 0.0) for k in ("Flagged photos (in vs out)", "Centroid method", "Order selection",
                                          "Left vs right orders", "Camera registration", "Lighting (lit vs unlit)")]
        conv_e = abs(phi) * rel
        sys_e = float(np.sqrt(sum(x * x for x in other)))
        out[L] = dict(rotation=phi, image_rotation=float(th[L]), photo_err=pe, other_photo_err=sys_e,
                      conversion_err=float(conv_e), err=float(np.sqrt(pe**2 + sys_e**2 + conv_e**2)),
                      n_obs=sum(o["to"] == L or o["ref"] == L for o in obs))
    return dict(settings=out, observations=obs, chi2=chi2, dof=dof, space="image", notes=notes)


def pick_reference(names, settings, singles) -> str:
    """The photo of the first setting (in photo order) with the most numbered orders; ties: the lower fit rms."""
    first = settings[names[0]]
    cand = [n for n in names if settings[n] == first]
    return max(cand, key=lambda n: (len(singles[n].orders), -singles[n].rms_px))


def _stem(p):
    from pathlib import Path

    return Path(p).stem


def measure(
    paths,
    settings,
    targets,
    cal: Calibration,
    *,
    reference=None,
    options: Options = Options(),
) -> MultiResult:
    """Several photos end to end. paths: photo files; settings: {photo name: setting label}; targets: one Targets for
    all photos or {name: Targets}."""
    from pathlib import Path
    from .io import load
    from .register import register

    paths = [Path(p) for p in paths]
    names = [p.stem for p in paths]
    tg = targets if isinstance(targets, dict) else {n: targets for n in names}
    spots, singles, lit, resaved = {}, {}, {}, {}
    failed = {}
    for p, n in zip(paths, names):
        ph = load(p, full_size=cal.size)
        try:
            spots[n] = sp.detect(ph, options.channel)
            singles[n] = measure_spots(spots[n], tg[n], cal, options=options, photo=n)
        except (ValueError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError) as e:  # no row / orders not numbered: no measurement
            failed[n] = f"{type(e).__name__}: {e}"
            spots.pop(n, None)
        else:
            lit[n], resaved[n] = ph.backlit(), ph.resaved
        del ph
    if failed:  # reported, not silently dropped (results.json notes)
        keep = [i for i, n in enumerate(names) if n not in failed]
        paths, names = [paths[i] for i in keep], [names[i] for i in keep]
    if options.reference not in ("given", "best"):
        raise ValueError(f"reference must be 'given' or 'best', not {options.reference!r}")
    ref = reference or (_stem(cal.reference_photo) if cal.reference_photo else names[0])
    ref = ref if ref in names else names[0]
    if options.reference == "best" and not reference:
        ref = pick_reference(names, settings, singles)
    regs = register(paths, paths[names.index(ref)], cal.f_px, cal.size, options.channel)
    for n in names:  # a moved camera: the calibration's pose is the reference's, so fit its spots in those pixels
        if (n != ref and (getattr(regs[n], "moved", False) or options.singles_in_reference)
                and np.all(np.isfinite(regs[n].H_rot))):  # H_rot = H for a moved camera
            singles[n] = measure_spots(map_spots(spots[n], regs[n].H_rot), tg[ref], cal, options=options, photo=n)
            if getattr(regs[n], "moved", False):
                singles[n].flags.append("camera moved: single-image value from its spots in the reference photo's "
                                        "pixels")
    res = analyse(
        names,
        settings,
        spots,
        regs,
        singles,
        cal,
        tg[ref],
        reference=ref,
        lit=lit,
        resaved=resaved,
        options=options,
    )
    for n, why in failed.items():
        res.notes.append(f"photo {n} ({settings.get(n, '')}): no measurement ({why})")
    if options.network:
        res.network = network(names, settings, spots, regs, singles, cal, tg[ref], res, lit=lit, resaved=resaved,
                              options=options)
    return res
