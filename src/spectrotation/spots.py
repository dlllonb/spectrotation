"""Finding the spot row, fitting spot centroids, and numbering the diffraction orders.

All positions returned are full-frame pixels (see io.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

from .io import Photo

NONE = 10**6  # "no order" label
MIN_SEEDS = 8  # fewer spots than this from find_row's horizontal search triggers the tilted-row search
HALF_WINDOW = (16, 10)  # spot fit window half sizes (full-frame px)


# ================================================================== the row
def find_row(photo: Photo, channel: str = "green", band_px: float = 250.0) -> dict:
    """Locate the 0th order and seed positions of the spots.

    0th = peak of the heavily smoothed laser signal (searched over the whole photo). Spots = local maxima of a
    difference of Gaussians, within `band_px` (full-frame) of the 0th's height, kept if they lie on a quadratic grown
    outward from the 0th. Returns x0, y0 (full frame), seeds (N, 2) sorted by x, and the quadratic (in x - x0).
    """
    sx, sy = photo.scale
    k = 1.0 / sx
    sig = photo.laser(channel)
    step = 4  # coarse search for the 0th
    small = sig[: sig.shape[0] // step * step, : sig.shape[1] // step * step]
    small = small.reshape(small.shape[0] // step, step, small.shape[1] // step, step).mean(axis=(1, 3))
    glow = ndi.gaussian_filter(small, 25 * k / step)
    yz, xz = np.unravel_index(np.argmax(glow), glow.shape)
    yz, xz = (yz + 0.5) * step, (xz + 0.5) * step
    y_lo = int(max(0, yz - band_px / sy))
    y_hi = int(min(sig.shape[0], yz + band_px / sy))
    b = sig[y_lo:y_hi]
    glow = ndi.gaussian_filter(b, 25 * k)  # refine the 0th in the band
    yz, xz = np.unravel_index(np.argmax(glow), glow.shape)
    dog = ndi.gaussian_filter(b, 2 * k) - ndi.gaussian_filter(b, 15 * k)
    pk = (dog == ndi.maximum_filter(dog, max(3, int(41 * k) | 1))) & (dog > 5)
    y, x = np.nonzero(pk)
    X = photo.to_full(np.c_[x, y + y_lo])
    Z = photo.to_full([xz, yz + y_lo])
    near = (np.abs(X[:, 0] - Z[0]) < 900) & (np.abs(X[:, 1] - Z[1]) < 60)
    c = _robust_poly(X[near, 0] - Z[0], X[near, 1], 1) if near.sum() >= 3 else np.r_[0.0, Z[1]]
    c = np.r_[0.0, c]
    keep = np.ones(len(X), bool)
    for it in range(6):
        r = X[:, 1] - np.polyval(c, X[:, 0] - Z[0])
        keep = (np.abs(r) < (25 if it < 2 else 6)) & (np.abs(X[:, 0] - Z[0]) < 900 + 900 * it)
        c = np.polyfit(X[keep, 0] - Z[0], X[keep, 1], 2)
    xy = X[keep]
    if len(xy) < MIN_SEEDS:  # the row is tilted in the image (camera rolled or oblique): search all directions
        tilted = _find_tilted_row(photo, sig, Z, k)
        if tilted is not None:
            return tilted
    return dict(x0=float(Z[0]), y0=float(np.polyval(c, 0.0)), seeds=xy[np.argsort(xy[:, 0])], quad=c)


def _find_tilted_row(photo: Photo, sig, Z, k, reach_px: float = 2500.0):
    """Fallback of find_row for a row at any angle in the image: spot candidates (difference-of-Gaussian peaks) over
    the whole photo; the direction through the 0th with the most candidates near it; then the same quadratic growth as
    find_row, in coordinates rotated to that direction. None if fewer than MIN_SEEDS spots are found."""
    dog = ndi.gaussian_filter(sig, 2 * k) - ndi.gaussian_filter(sig, 15 * k)
    pk = (dog == ndi.maximum_filter(dog, max(3, int(41 * k) | 1))) & (dog > 5)
    y, x = np.nonzero(pk)
    X = photo.to_full(np.c_[x, y]) - Z
    X = X[np.hypot(*X.T) < reach_px]
    if len(X) < MIN_SEEDS:
        return None
    angles = np.radians(np.arange(-60.0, 60.01, 0.25))
    counts = [np.sum(np.abs(-np.sin(a) * X[:, 0] + np.cos(a) * X[:, 1]) < 8) for a in angles]
    a = angles[int(np.argmax(counts))]
    ca, sa = np.cos(a), np.sin(a)
    U = np.c_[ca * X[:, 0] + sa * X[:, 1], -sa * X[:, 0] + ca * X[:, 1]]  # along, across the row
    c = np.r_[0.0, 0.0, 0.0]
    for it in range(6):
        keep = (np.abs(U[:, 1] - np.polyval(c, U[:, 0])) < (25 if it < 2 else 6)) & (np.abs(U[:, 0]) < 900 + 900 * it)
        if keep.sum() < 3:
            return None
        c = np.polyfit(U[keep, 0], U[keep, 1], 2)
    if keep.sum() < MIN_SEEDS:
        return None
    xy = X[keep] + Z
    return dict(x0=float(Z[0]), y0=float(Z[1]), seeds=xy[np.argsort(xy[:, 0])], quad=None)


def _robust_poly(x, y, deg, n_iter=5):
    use = np.ones(len(x), bool)
    for _ in range(n_iter):
        c = np.polyfit(x[use], y[use], deg)
        r = y - np.polyval(c, x)
        use = np.abs(r) < max(4 * 1.4826 * np.median(np.abs(r[use])), 1.0)
    return c


# ================================================================== spot centroids
def gauss_model(p, xx, yy):
    """Rotated elliptical Gaussian on a tilted plane."""
    A, x0, y0, sx, sy, th, b0, bx, by = p
    c, s = np.cos(th), np.sin(th)
    u = c * (xx - x0) + s * (yy - y0)
    v = -s * (xx - x0) + c * (yy - y0)
    return A * np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2)) + b0 + bx * (xx - x0) + by * (yy - y0)


def fit_spot(sig, clipped, xs, ys, hx, hy):
    """Gaussian + plane fit in a window around the native-pixel seed; clipped pixels are left out of the fit.

    Returns (params, n_clipped, rms, core) where core is the centroid of the clipped pixels in the window (native px)
    or None when nothing is clipped.
    """
    xs, ys = int(round(xs)), int(round(ys))
    sl = (slice(ys - hy, ys + hy + 1), slice(xs - hx, xs + hx + 1))
    d, cm = sig[sl], clipped[sl]
    yy, xx = np.mgrid[ys - hy : ys + hy + 1, xs - hx : xs + hx + 1].astype(float)
    use = ~cm
    b0 = np.percentile(d, 20)
    A0 = max(d.max() - b0, 1.0)
    w = np.clip(d - b0, 0, None) ** 2
    x0, y0 = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
    p0 = [A0, x0, y0, 2.5, 1.5, 0.0, b0, 0.0, 0.0]
    lo = [0, x0 - hx, y0 - hy, 0.5, 0.4, -np.pi / 2, -np.inf, -np.inf, -np.inf]
    hi = [np.inf, x0 + hx, y0 + hy, 3 * hx, 3 * hy, np.pi / 2, np.inf, np.inf, np.inf]
    sol = least_squares(lambda p: gauss_model(p, xx[use], yy[use]) - d[use], p0, bounds=(lo, hi), x_scale="jac")
    n_clip = int(cm.sum())
    core = None
    if n_clip:
        lab, _ = ndi.label(cm)
        k = lab[
            int(np.clip(round(sol.x[2]) - (ys - hy), 0, cm.shape[0] - 1)),
            int(np.clip(round(sol.x[1]) - (xs - hx), 0, cm.shape[1] - 1)),
        ]
        if k == 0:  # fit centre outside the clipped blob: take the largest blob
            k = 1 + int(np.argmax(ndi.sum(cm, lab, range(1, lab.max() + 1))))
        sel = lab == k
        core = (float(xx[sel].mean()), float(yy[sel].mean()))
    return sol.x, n_clip, float(np.sqrt(np.mean(sol.fun**2))), core


@dataclass
class Spots:
    """Spot table, full-frame pixels, sorted by x."""

    x: np.ndarray
    y: np.ndarray
    amp: np.ndarray
    sig_x: np.ndarray
    sig_y: np.ndarray
    n_clip: np.ndarray  # clipped pixels in the fit window (native px)
    rms: np.ndarray
    x_core: np.ndarray  # centroid of the clipped core (nan when nothing is clipped)
    y_core: np.ndarray
    x0: float  # rough 0th position (glow peak)
    y0: float

    def __len__(self):
        return len(self.x)

    @classmethod
    def from_rows(cls, rows, x0, y0):
        """Build from spot-table rows (the layout written by Spots and used in the test fixtures)."""
        r = np.asarray(rows, float)
        return cls(*(r[:, i] for i in range(9)), x0=float(x0), y0=float(y0))


def detect(photo: Photo, channel: str = "green") -> Spots:
    """Find and fit every spot in the row (two passes: the second window is centred on the first fit)."""
    row = find_row(photo, channel)
    sig, clipped = photo.laser(channel), photo.clipped()
    hx = int(round(HALF_WINDOW[0] / photo.scale[0]))
    hy = int(round(HALF_WINDOW[1] / photo.scale[1]))
    rows = []
    for x, y in row["seeds"]:
        xn, yn = photo.to_native([x, y])
        try:
            p, *_ = fit_spot(sig, clipped, xn, yn, hx, hy)
            p, ncl, rms, core = fit_spot(sig, clipped, p[1], p[2], hx, hy)
        except (ValueError, IndexError):  # no fittable spot here (edge of the photo, or nothing above background)
            continue
        X = photo.to_full([p[1], p[2]])
        C = photo.to_full(core) if core is not None else (np.nan, np.nan)
        rows.append([X[0], X[1], p[0], abs(p[3]) * photo.scale[0], abs(p[4]) * photo.scale[1], ncl, rms, C[0], C[1]])
    rows = np.array(rows)
    rows = rows[np.argsort(rows[:, 0])]
    rows = rows[np.r_[True, np.diff(rows[:, 0]) > 15]]  # two seeds converging on one spot
    return Spots.from_rows(rows, row["x0"], row["y0"])


# ================================================================== order numbers
def index_orders(x, x0, inner_px: float = 150.0, seed_px: float = 600.0, tol: float = 0.25) -> np.ndarray:
    """Order number of each spot (NONE if it doesn't fit the pattern). m = 0 at the 0th, m > 0 to the right.

    1. Seed: spots between inner_px and seed_px from the 0th (clear of its glow). The step near the 0th comes from
       the gaps between neighbouring spots, each divided by its whole number of steps (gaps can span missing orders).
       On each side the seeds are numbered by a constant-step walk up to an unknown first number k (searched around
       distance / step); the (k_left, k_right) pair giving the smoothest curve x(m) through the 0th (x0) wins.
    2. Grow outward one spot at a time: predict the next orders from a smooth curve through the outermost numbered
       ones on that side, assign the spot to the order it lands on (within `tol` of a step), skip it otherwise.
    3. The spots near the 0th (|x - x0| < inner_px, the saturated +-1 orders) are numbered last from the full curve,
       one spot per order (the closest).
    """
    x = np.asarray(x, float)
    d = x - x0
    m = np.full(len(x), NONE)
    sides, walks, first = {}, {}, {}
    g = []
    for sgn in (+1, -1):
        q = np.sort(sgn * d[(sgn * d > inner_px) & (sgn * d < 1000)])
        g += list(np.diff(q))
    g = np.array(g)
    if len(g) < 2:
        raise ValueError("too few spots near the 0th to number the orders")
    step0 = float(np.percentile(g, 20))
    step = float(np.median(g / np.maximum(1, np.round(g / step0))))
    for sgn in (+1, -1):
        idx = np.where((sgn * d > inner_px) & (sgn * d < seed_px))[0]
        idx = idx[np.argsort(sgn * d[idx])]
        if len(idx) < 2:
            idx = np.where(sgn * d > inner_px)[0]
            idx = idx[np.argsort(sgn * d[idx])][:4]
        if len(idx) < 2:
            raise ValueError("too few spots near the 0th to number the orders")
        rel, cur, last = [0], 0, d[idx[0]]
        for k in idx[1:]:
            cur += max(1, int(round(sgn * (d[k] - last) / step)))
            rel.append(cur)
            last = d[k]
        sides[sgn], walks[sgn] = idx, np.array(rel)
        first[sgn] = max(1, int(round(sgn * d[idx[0]] / step)))
    best = None
    rng = lambda sgn: range(max(1, first[sgn] - 2), first[sgn] + 3)
    for kL in rng(-1):
        for kR in rng(+1):
            mm = np.r_[0, -(walks[-1] + kL), walks[+1] + kR]
            xx = np.r_[0.0, d[sides[-1]], d[sides[+1]]]
            w = np.r_[0.4, np.ones(len(xx) - 1)]
            c = np.polyfit(mm, xx, 2, w=w)
            score = np.sqrt(np.mean((w * (np.polyval(c, mm) - xx)) ** 2)) / abs(c[1])
            if best is None or score < best[0]:
                best = (score, kL, kR)
    _, kL, kR = best
    m[sides[-1]] = -(walks[-1] + kL)
    m[sides[+1]] = walks[+1] + kR
    for sgn in (+1, -1):  # grow outward
        out = np.where(sgn * d >= seed_px)[0]
        out = out[np.argsort(sgn * d[out])]
        for k in out:
            lab = np.where((m != NONE) & (sgn * m > 0))[0]
            lab = lab[np.argsort(sgn * m[lab])][-8:]
            c = np.polyfit(m[lab], x[lab], 1 if len(lab) < 4 else (2 if len(lab) < 7 else 3))
            cand = sgn * m[lab][-1] + np.arange(1, 6)
            xp = np.polyval(c, sgn * cand)
            stp = np.abs(np.polyval(np.polyder(c), sgn * cand))
            j = int(np.argmin(np.abs(xp - x[k])))
            if abs(xp[j] - x[k]) < tol * stp[j]:
                m[k] = sgn * cand[j]
    ok = m != NONE  # the saturated orders next to the 0th
    lab_c = np.polyfit(np.r_[0, m[ok]], np.r_[x0, x[ok]], min(5, ok.sum() // 4))
    for mm in (-2, -1, 1, 2):
        if np.any(m == mm):
            continue
        xp = np.polyval(lab_c, mm)
        stp = abs(np.polyval(np.polyder(lab_c), mm))
        near = np.where((m == NONE) & (np.abs(d) <= inner_px + stp) & (np.abs(x - xp) < tol * stp))[0]
        if len(near):
            m[near[np.argmin(np.abs(x[near] - xp))]] = mm
    return m


def zeroth(x, m) -> float:
    """0th-order x from the smooth curve through the numbered orders (the 0th itself is saturated)."""
    ok = m != NONE
    return float(np.polyval(np.polyfit(m[ok], x[ok], min(5, ok.sum() // 4)), 0.0))


# ================================================================== observations for the model fit
def observations(
    spots: Spots,
    m=None,
    *,
    positions: str = "fit",
    weights: str = "saturation",
    sigma=(0.3, 2.0),
    outer_px: float = 1500.0,
    max_clip=None,
):
    """Orders, pixel positions and position errors for the model fit, plus the anchor pixel (0th estimate).

    positions: "fit"  = Gaussian-fit centroid for every spot;
               "core" = centroid of the clipped core for clipped spots, Gaussian fit otherwise.
    weights:   "saturation" = sigma[0] for unclipped spots, sigma[1] for clipped ones;
               "distance"   = sigma[0] beyond outer_px from the 0th, sigma[1] inside (the 12-10 analysis).
    max_clip:  leave out spots with more clipped pixels than this (None = keep all).
    """
    m = index_orders(spots.x, spots.x0) if m is None else np.asarray(m)
    ok = m != NONE
    if max_clip is not None:
        ok &= spots.n_clip <= max_clip
    x, y = spots.x.copy(), spots.y.copy()
    if positions == "core":
        c = np.isfinite(spots.x_core)
        x[c], y[c] = spots.x_core[c], spots.y_core[c]
    x0 = zeroth(spots.x, np.where(m != NONE, m, NONE))
    order = np.argsort(m[ok])
    orders, pix = m[ok][order], np.c_[x[ok], y[ok]][order]
    if weights == "saturation":
        sig = np.where(spots.n_clip[ok][order] > 0, sigma[1], sigma[0])
    else:
        sig = np.where(np.abs(pix[:, 0] - x0) >= outer_px, sigma[0], sigma[1])
    anchor = np.array([x0, float(np.interp(x0, pix[:, 0], pix[:, 1]))])
    return orders, pix, sig, anchor
