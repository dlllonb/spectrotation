"""Finding the spot row, fitting spot centroids, and numbering the diffraction orders.

All positions returned are full-frame pixels (see io.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

from . import filters as flt
from .io import Photo

NONE = 10**6  # "no order" label
MIN_SEEDS = 8  # fewer spots than this from find_row's horizontal search triggers the tilted-row search
HALF_WINDOW = (16, 10)  # spot fit window half sizes (full-frame px)


# ================================================================== the row
def find_row(photo: Photo, channel: str = "green", band_px: float = 250.0) -> dict:
    """Locate the 0th order (glow peak) and seed positions of the spots. Two searches: the band search around the 0th
    (_find_row_band, v0.1) and the RANSAC row search (_find_row_ransac, robust to a speckled glow and any row angle);
    the one whose seeds get more consistent order numbers wins (ties: the band search)."""
    sig = photo.laser(channel)
    k = 1.0 / photo.scale[0]
    Z = photo.to_full(_glow_peak(sig, k, photo.scale[1], band_px))
    band = _find_row_band(photo, channel, band_px)
    robust = _find_row_ransac(photo, sig, Z, k)
    best = band if robust is None or _n_numbered(robust) <= _n_numbered(band) else robust
    # The brightest glow is not always the 0th (12-14 cam1: diffuse scattered laser light on the screen, brighter
    # than the 0th's glow when smoothed). Other glow peaks are tried as the 0th with the RANSAC search; one wins
    # only with clearly more consistently numbered spots (a real row: 34 vs ~10 on 12-14).
    nb = _n_numbered(best)
    for Zc in _other_glow_peaks(sig, k, photo, Z):
        alt = _find_row_ransac(photo, sig, Zc, k)
        if alt is not None:
            na = _n_numbered(alt)
            if na >= max(MIN_SEEDS, 1.5 * nb):
                best, nb = alt, na
    return best


def _other_glow_peaks(sig, k, photo: Photo, Z, n: int = 3, min_sep_px: float = 600.0, step: int = 8):
    """Up to n further peaks of the heavily smoothed laser signal (full frame), at least min_sep_px from Z and from
    each other, each at least 20 % of the brightest one: other candidates for the 0th order."""
    small = sig[: sig.shape[0] // step * step, : sig.shape[1] // step * step]
    small = small.reshape(small.shape[0] // step, step, small.shape[1] // step, step).mean(axis=(1, 3))
    g = flt.gaussian(small, 25 * k / step)
    pk = (g == flt.maximum(g, max(3, int(151 * k / step) | 1))) & (g > 0.2 * g.max())
    y, x = np.nonzero(pk)
    order = np.argsort(g[y, x])[::-1]
    out, taken = [], [np.asarray(Z, float)]
    for i in order:
        P = photo.to_full([(x[i] + 0.5) * step, (y[i] + 0.5) * step])
        if all(np.hypot(*(P - q)) > min_sep_px for q in taken):
            out.append(P)
            taken.append(P)
        if len(out) >= n:
            break
    return out


def _n_numbered(row) -> int:
    """How many seeds of a row candidate get a consistent order number (0 if numbering fails): picks the real row."""
    try:
        return int(np.sum(index_orders(row["seeds"][:, 0], row["x0"]) != NONE))
    except (ValueError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError):
        return 0


def _glow_peak(sig, k, scale_y: float, band_px: float = 250.0, step: int = 4):
    """Native-pixel 0th estimate: peak of the heavily smoothed laser signal, coarse (step x step binned) over the whole
    photo, then refined at full resolution in a band of +-band_px (full frame) around it (as the v0.1 search)."""
    small = sig[: sig.shape[0] // step * step, : sig.shape[1] // step * step]
    small = small.reshape(small.shape[0] // step, step, small.shape[1] // step, step).mean(axis=(1, 3))
    yz, xz = np.unravel_index(np.argmax(flt.gaussian(small, 25 * k / step)), small.shape)
    yz = (yz + 0.5) * step
    y_lo = int(max(0, yz - band_px / scale_y))
    y_hi = int(min(sig.shape[0], yz + band_px / scale_y))
    yz, xz = np.unravel_index(np.argmax(flt.gaussian(sig[y_lo:y_hi], 25 * k)), (y_hi - y_lo, sig.shape[1]))
    return np.array([float(xz), float(yz + y_lo)])


def _find_row_band(photo: Photo, channel: str = "green", band_px: float = 250.0) -> dict:
    """Locate the 0th order and seed positions of the spots.

    0th = peak of the heavily smoothed laser signal (searched over the whole photo). Spots = local maxima of a
    difference of Gaussians, within `band_px` (full-frame) of the 0th's height, kept if they lie on a quadratic grown
    outward from the 0th. Returns x0, y0 (full frame), seeds (N, 2) sorted by x, and the quadratic (in x - x0).
    Fallback: a search over all directions when few spots are found (tilted rows). (The v0.1 row search.)
    """
    sx, sy = photo.scale
    k = 1.0 / sx
    sig = photo.laser(channel)
    step = 4  # coarse search for the 0th
    small = sig[: sig.shape[0] // step * step, : sig.shape[1] // step * step]
    small = small.reshape(small.shape[0] // step, step, small.shape[1] // step, step).mean(axis=(1, 3))
    glow = flt.gaussian(small, 25 * k / step)
    yz, xz = np.unravel_index(np.argmax(glow), glow.shape)
    yz, xz = (yz + 0.5) * step, (xz + 0.5) * step
    y_lo = int(max(0, yz - band_px / sy))
    y_hi = int(min(sig.shape[0], yz + band_px / sy))
    b = sig[y_lo:y_hi]
    glow = flt.gaussian(b, 25 * k)  # refine the 0th in the band
    yz, xz = np.unravel_index(np.argmax(glow), glow.shape)
    dog = flt.gaussian(b, 2 * k) - flt.gaussian(b, 15 * k)
    pk = (dog == flt.maximum(dog, max(3, int(41 * k) | 1))) & (dog > 5)
    y, x = np.nonzero(pk)
    X = photo.to_full(np.c_[x, y + y_lo])
    Z = photo.to_full([xz, yz + y_lo])
    near = (np.abs(X[:, 0] - Z[0]) < 900) & (np.abs(X[:, 1] - Z[1]) < 60)
    c = _robust_poly(X[near, 0] - Z[0], X[near, 1], 1) if near.sum() >= 3 else np.r_[0.0, Z[1]]
    c = np.r_[0.0, c]
    keep = np.ones(len(X), bool)
    for it in range(6):
        r = X[:, 1] - np.polyval(c, X[:, 0] - Z[0])
        new = (np.abs(r) < (25 if it < 2 else 6)) & (np.abs(X[:, 0] - Z[0]) < 900 + 900 * it)
        if new.sum() < 3:  # nothing along this line (a strongly tilted row): stop, the tilted search takes over
            keep = new if it == 0 else keep
            break
        keep = new
        c = np.polyfit(X[keep, 0] - Z[0], X[keep, 1], 2)
    xy = X[keep]
    out = dict(x0=float(Z[0]), y0=float(np.polyval(c, 0.0)), seeds=xy[np.argsort(xy[:, 0])], quad=c)
    if len(xy) < MIN_SEEDS:  # the row is tilted in the image (camera rolled or oblique): search all directions
        tilted = _find_tilted_row(photo, sig, Z, k)
        if tilted is not None:
            out = tilted
    return out


def _find_row_ransac(
    photo: Photo, sig, Z, k, glow_px: float = 600.0, tol_px: float = 6.0, n_top: int = 80, through_px: float = 150.0
):
    """Row search robust to a speckled 0th glow (12-11 data, where speckle peaks near the 0th steer the band search's
    first line fit) and to any row angle. The row direction comes from a RANSAC line through the strongest spot
    candidates outside `glow_px` of the glow peak (any angle; the line must pass within `through_px` of the glow
    peak); the row is then grown along that direction, as a line first, then a quadratic (curved rows, wide lenses).
    Candidates inside `glow_px` are kept only if at least half as strong as the typical row spot. Clipped pixels
    are filled with the image maximum first (a saturated spot
    is a hole in the laser signal, the colour difference), and the peak filter is sized for elongated, speckled spots
    (one peak per spot, orders >= 61 px apart). None if fewer than MIN_SEEDS spots are found."""
    cl = photo.clipped()
    lab, n = ndi.label(cl)
    if n:  # fill small clipped blobs only (spot cores), not large clipped areas (daylight, lamps)
        size = ndi.sum(cl, lab, np.arange(1, n + 1))
        small = np.r_[False, size < 3000 * k * k]
        sig = np.where(small[lab], sig.max(), sig)
    dog = flt.gaussian(sig, 3 * k) - flt.gaussian(sig, 15 * k)
    noise = 1.4826 * np.median(np.abs(dog - np.median(dog)))
    pk = (dog == flt.maximum(dog, max(3, int(61 * k) | 1))) & (dog > max(5.0, 6.0 * noise))
    y, x = np.nonzero(pk)
    val = dog[y, x]
    X = photo.to_full(np.c_[x, y]) - Z
    far = np.hypot(*X.T) > glow_px
    C = X[far][np.argsort(val[far])[::-1][:n_top]]
    best, best_n = None, 0
    for i in range(len(C)):
        d = C[i + 1 :] - C[i]
        L = np.hypot(*d.T)
        for u in d[L > 50] / L[L > 50, None]:
            if abs(C[i] @ np.r_[-u[1], u[0]]) > through_px:  # the row passes (near) the 0th
                continue
            n = int(np.sum(np.abs((C - C[i]) @ np.r_[-u[1], u[0]]) < tol_px))
            if n > best_n:
                best, best_n = (C[i], u), n
    if best is None or best_n < 3:
        return None
    p, u = best
    u = u if u[0] >= 0 else -u
    U = np.c_[X @ u, X @ np.r_[-u[1], u[0]]]  # along, across the row (origin at the glow peak)
    on_line = far & (np.abs(U[:, 1] - p @ np.r_[-u[1], u[0]]) < tol_px)
    strong = far | (val > 0.5 * np.median(val[on_line]))
    c = np.r_[0.0, 0.0, p @ np.r_[-u[1], u[0]]]
    for it in range(6):
        keep = strong & (np.abs(U[:, 1] - np.polyval(c, U[:, 0])) < (25 if it < 2 else tol_px))
        keep &= np.abs(U[:, 0]) < 900 + 900 * it
        if keep.sum() < 3:
            return None
        c = np.r_[0.0, np.polyfit(U[keep, 0], U[keep, 1], 1)] if it < 3 else np.polyfit(U[keep, 0], U[keep, 1], 2)
    if keep.sum() < MIN_SEEDS:
        return None
    xy = X[keep] + Z
    y0 = Z + np.polyval(c, 0.0) * np.r_[-u[1], u[0]]
    return dict(x0=float(Z[0]), y0=float(y0[1]), seeds=xy[np.argsort(xy[:, 0])], quad=None)


def _find_tilted_row(photo: Photo, sig, Z, k, reach_px: float = 2500.0):
    """Fallback of find_row for a row at any angle in the image: spot candidates (difference-of-Gaussian peaks) over
    the whole photo; the direction through the 0th with the most candidates near it; then the same quadratic growth as
    find_row, in coordinates rotated to that direction. None if fewer than MIN_SEEDS spots are found."""
    dog = flt.gaussian(sig, 2 * k) - flt.gaussian(sig, 15 * k)
    pk = (dog == flt.maximum(dog, max(3, int(41 * k) | 1))) & (dog > 5)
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


def gauss_jac(p, xx, yy):
    """Analytic Jacobian of gauss_model w.r.t. its 9 parameters (columns in the order of p)."""
    A, x0, y0, sx, sy, th, b0, bx, by = p
    c, s = np.cos(th), np.sin(th)
    dx, dy = xx - x0, yy - y0
    u = c * dx + s * dy
    v = -s * dx + c * dy
    E = np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))
    g = A * E
    J = np.empty((xx.size, 9))
    J[:, 0] = E
    J[:, 1] = g * (u * c / sx**2 - v * s / sy**2) - bx
    J[:, 2] = g * (u * s / sx**2 + v * c / sy**2) - by
    J[:, 3] = g * u**2 / sx**3
    J[:, 4] = g * v**2 / sy**3
    J[:, 5] = g * u * v * (1 / sy**2 - 1 / sx**2)
    J[:, 6] = 1.0
    J[:, 7] = dx
    J[:, 8] = dy
    return J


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
    xu, yu, du = xx[use], yy[use], d[use]
    sol = least_squares(lambda p: gauss_model(p, xu, yu) - du, p0, jac=lambda p: gauss_jac(p, xu, yu),
                        bounds=(lo, hi), x_scale="jac")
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
    spots = Spots.from_rows(rows, row["x0"], row["y0"])
    return recentre_on_brightest(photo, spots) if ZEROTH_BY_BRIGHTNESS else spots


ZEROTH_BY_BRIGHTNESS = True  # detect(): the 0th estimate is moved onto the brightest central order (below)


def recentre_on_brightest(photo: Photo, spots: Spots, kmax: int = 3, half_px: float = 12.0,
                          margin: float = 1.3, min_px: int = 20) -> Spots:
    """Put the rough 0th (spots.x0, y0) on the brightest of the central orders.

    The glow peak (find_row) can sit next to the 0th rather than on it when the speckle glow around the 0th is
    lopsided (12-14 cam2: one order off in some photos, the other way in others). The single-image model cannot
    notice: a one-order shift of the numbering is absorbed by the beam yaw (~2.3 deg per order on 12-14) at almost the
    same rms, while the photo's angle moves by 0.01-0.03 deg. Physical rule: the 0th is the brightest order (a wire
    grid of wire fraction f puts (1 - f)^2 in the 0th and (sin(pi f) / pi)^2 in each first order: the 0th is the
    brightest for f below ~0.85). Clipped pixels are counted in a (2 half_px + 1)^2 window (full-frame px) around
    orders -kmax..kmax (curves through the numbered spots); if order k != 0 has more than `margin` times the 0th's
    count, x0, y0 move onto it. Unchanged when the numbering fails, too few spots are numbered or the brightest order
    has fewer than `min_px` clipped pixels (stray pixels must not move a dim or blocked 0th). Orders whose predicted
    position is off the frame count 0. Changes `spots` in place and returns it.
    """
    try:
        m = index_orders(spots.x, spots.x0)
    except (ValueError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError):
        return spots
    ok = m != NONE
    if ok.sum() < MIN_SEEDS:
        return spots
    cx = np.polyfit(m[ok], spots.x[ok], min(5, ok.sum() // 4))
    cy = np.polyfit(m[ok], spots.y[ok], 2)
    clip = photo.clipped()
    hx = max(1, int(round(half_px / photo.scale[0])))
    hy = max(1, int(round(half_px / photo.scale[1])))
    counts = {}
    for k in range(-kmax, kmax + 1):
        xn, yn = photo.to_native([np.polyval(cx, k), np.polyval(cy, k)])
        xi, yi = int(round(xn)), int(round(yn))
        if not (0 <= xi < clip.shape[1] and 0 <= yi < clip.shape[0]):
            counts[k] = 0  # off the frame (a negative slice stop would wrap around)
            continue
        counts[k] = int(clip[max(yi - hy, 0) : yi + hy + 1, max(xi - hx, 0) : xi + hx + 1].sum())
    best = max(counts, key=counts.get)
    if best == 0 or counts[best] < min_px or counts[best] <= margin * max(counts[0], 1):
        return spots
    spots.x0, spots.y0 = float(np.polyval(cx, best)), float(np.polyval(cy, best))
    return spots


# ================================================================== order numbers
def index_orders(
    x, x0, inner_px: float = 150.0, seed_px: float = 600.0, tol: float = 0.25, tol_far: float = 0.32
) -> np.ndarray:
    """Order number of each spot (NONE if it doesn't fit the pattern). m = 0 at the 0th, m > 0 to the right.

    1. Seed: spots between inner_px and seed_px from the 0th (clear of its glow). The step near the 0th comes from
       the gaps between neighbouring spots, each divided by its whole number of steps (gaps can span missing orders).
       On each side the seeds are numbered by a constant-step walk up to an unknown first number k (searched around
       distance / step); the (k_left, k_right) pair giving the smoothest curve x(m) through the 0th (x0) wins.
    2. Grow outward one spot at a time: predict the next orders from a smooth curve through the outermost numbered
       ones on that side, assign the spot to the order it lands on (within `tol_far` of a step: smeared far-side
       spots sit up to ~0.3 step off), skip it otherwise. Two peaks less than half a step apart compete for one
       order: the one nearer the position predicted from the spots before keeps it.
    3. The spots near the 0th (|x - x0| < inner_px, the saturated +-1 orders) are numbered last from the full curve,
       one spot per order (the closest).
    """
    x = np.asarray(x, float)
    d = x - x0
    m = np.full(len(x), NONE)
    sides, walks, first = {}, {}, {}
    ga = np.diff(np.sort(x))  # rough step from all gaps: scale the windows to the pattern (never below the defaults)
    s0 = float(np.median(ga[ga > 0.5 * np.median(ga)])) if len(ga) > 2 else 100.0
    inner_px, seed_px, reach = max(inner_px, 0.7 * s0), max(seed_px, 6 * s0), max(1000.0, 10 * s0)
    g = []
    for sgn in (+1, -1):
        q = np.sort(sgn * d[(sgn * d > inner_px) & (sgn * d < reach)])
        g += list(np.diff(q))
    g = np.array(g)
    if len(g) < 2:
        raise ValueError("too few spots near the 0th to number the orders")
    gg = g[g > 0.5 * np.median(g)]  # an extra (ghost) spot splits a gap into two short ones: leave those out
    step0 = float(np.percentile(gg if len(gg) >= 2 else g, 20))
    step = float(np.median(g / np.maximum(1, np.round(g / step0))))
    for sgn in (+1, -1):
        idx = np.where((sgn * d > inner_px) & (sgn * d < seed_px))[0]
        idx = idx[np.argsort(sgn * d[idx])]
        if len(idx) < 2:
            idx = np.where(sgn * d > inner_px)[0]
            idx = idx[np.argsort(sgn * d[idx])][:4]
        if len(idx) < 2:
            raise ValueError("too few spots near the 0th to number the orders")
        rel, cur, last, use = [0], 0, d[idx[0]], [idx[0]]
        for k in idx[1:]:
            n = int(round(sgn * (d[k] - last) / step))
            if n < 1:  # closer than half a step to the previous seed: one of the two is not an order (e.g. a
                # smeared spot split into two peaks); keep the one nearer the constant-step position
                if len(use) >= 2:
                    e = d[use[-2]] + sgn * step * (rel[-1] - rel[-2])
                    if abs(d[k] - e) < abs(last - e):
                        use[-1], last = k, d[k]
                continue
            cur += n
            rel.append(cur)
            use.append(k)
            last = d[k]
        idx = np.array(use)
        if len(idx) < 2:
            raise ValueError("too few spots near the 0th to number the orders")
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
            cand = sgn * m[lab][-1] + np.arange(1, 6)
            f = _order_curve(m[m != NONE], x[m != NONE], x0)  # physics prior: grating equation seen in projection
            last, prev = lab[-1], lab[:-1][-4:]
            if len(prev) >= 2:
                cl = np.polyfit(m[prev], x[prev], 1)  # local step and the last order's position without the last spot
                if abs(x[k] - x[last]) < 0.5 * abs(cl[0]):
                    # a smeared spot split into two peaks: both compete for the last order; the one nearer the
                    # position predicted from the spots before keeps it (the other is left unnumbered)
                    e = np.polyval(cl, m[last])
                    if abs(x[k] - e) < abs(x[last] - e):
                        m[k], m[last] = m[last], NONE
                    continue
            if f is not None:
                xp, stp = f(sgn * cand), np.abs(f(sgn * cand + 0.5) - f(sgn * cand - 0.5))
            else:
                c = np.polyfit(m[lab], x[lab], 1 if len(lab) < 4 else (2 if len(lab) < 7 else 3))
                xp = np.polyval(c, sgn * cand)
                stp = np.abs(np.polyval(np.polyder(c), sgn * cand))
            j = int(np.argmin(np.abs(xp - x[k])))
            if abs(xp[j] - x[k]) < tol_far * stp[j]:
                m[k] = sgn * cand[j]
    m = _clean_orders(x, m, x0, tol)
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


def _clean_orders(x, m, x0, tol, n_iter: int = 2):
    """Check the numbering against the grating curve (_order_curve) fitted to all numbered spots: un-number spots more
    than `tol` of a step off it, then give unnumbered spots the free order they land within `tol` of (the closest spot
    per order). No change if the curve can't be fitted."""
    m = m.copy()
    for _ in range(n_iter):
        ok = m != NONE
        f = _order_curve(m[ok], x[ok], x0)
        if f is None:
            return m
        stp = lambda mm, f=f: np.abs(f(mm + 0.5) - f(mm - 0.5))  # noqa: E731
        bad = ok & (np.abs(x - f(np.where(ok, m, 0))) > tol * stp(np.where(ok, m, 0)))
        m[bad] = NONE
        ok = m != NONE
        lo, hi = int(m[ok].min()) - 3, int(m[ok].max()) + 3
        for mm in range(lo, hi + 1):
            if abs(mm) < 3 or np.any(m == mm):  # the 0th and +-1, +-2 are handled by index_orders
                continue
            xp = f(np.r_[float(mm)])[0]
            free = np.where((m == NONE) & (np.abs(x - xp) < tol * stp(np.r_[float(mm)])[0]))[0]
            if len(free):
                m[free[np.argmin(np.abs(x[free] - xp))]] = mm
    return m


def _order_curve(m, x, x0, s0: float = 0.0266):
    """Spot position along the image x-axis vs order: x(m) = (a + b t) / (1 + c t), t = tan(asin(m s)) (the grating
    equation on a flat screen, seen through a perspective camera: a 1-D projective map of t), through (0, x0) loosely.
    Fitted to the numbered spots (s = lambda/d free, from s0). Returns f(m), or None with too few spots / no fit."""
    m, x = np.asarray(m, float), np.asarray(x, float)
    if len(m) < 6 or np.ptp(m) < 6:
        return None
    sc = max(np.ptp(x), 1.0)

    def model(p, mm):
        t = np.tan(np.arcsin(np.clip(mm * p[3], -0.95, 0.95)))
        return p[0] + p[1] * t / (1 + p[2] * t)

    def jac(p):
        u = m * p[3]
        inside = np.abs(u) < 0.95
        uc = np.clip(u, -0.95, 0.95)
        t = np.tan(np.arcsin(uc))
        q = 1 + p[2] * t
        dt_ds = np.where(inside, m / (1 - uc * uc) ** 1.5, 0.0)
        J = np.c_[np.ones_like(t), t / q, -p[1] * t * t / q**2, p[1] / q**2 * dt_ds] / sc
        return np.r_[J, [[0.1 / sc, 0.0, 0.0, 0.0]]]  # the 0th: t = 0

    b0 = np.polyfit(np.tan(np.arcsin(np.clip(m * s0, -0.95, 0.95))), x, 1)[0]
    res = lambda p: np.r_[(model(p, m) - x) / sc, 0.1 * (model(p, np.r_[0.0]) - x0) / sc]  # noqa: E731
    try:
        sol = least_squares(res, [x0, b0, 0.0, s0], jac=jac, x_scale=[sc, abs(b0) + 1, 0.1, s0])
    except ValueError:
        return None
    if not sol.success or abs(sol.x[2] * np.tan(np.arcsin(min(0.95, np.max(np.abs(m)) * sol.x[3])))) > 0.8:
        return None
    return lambda mm: model(sol.x, np.asarray(mm, float))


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
