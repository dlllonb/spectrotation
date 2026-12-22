"""Perspective: the screen plane's orientation from a rectangle on it, and the face-on (rectified) view.

A camera that is not square to the screen makes lines that are parallel on the screen converge in the photo, so a
string 20 px beside the row reads a different angle than the row even when they are parallel (12-17: 0.014-0.035 deg
for a camera 6-15 deg off square). Any rectangle lying on the screen fixes this: the printed square of the site plan,
or a window frame. Its two pairs of opposite edges meet at two vanishing points; with the focal length known, the line
through them gives the screen normal in the camera frame. Rotating the (virtual) camera to face the screen then
removes the perspective; angles in that view are angles on the screen.

Edges are measured, not clicked: between each pair of marked corners the edge is located to sub-pixel precision on
gradient profiles (inner 80 % of the side), and a straight line is fitted in undistorted coordinates. The rectangle's
aspect ratio need not be known. Several rectangles are averaged; their spread is reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

SEARCH = 15.0  # px either side of the clicked side


@dataclass
class Plane:
    normal: np.ndarray  # unit screen normal in the camera frame (pointing back toward the camera)
    normal_err: np.ndarray  # (2,) rms error of the normal's x and y components (rad), from the edge fits
    tilt_deg: tuple  # (about the image y axis, about the image x axis): how far the camera is off square
    per_rectangle: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def _edge_points(gray, p0, p1, expect=None, half=2.0):
    """Sub-pixel edge positions along the side p0 -> p1 (px): max |gradient| on profiles across it. `expect`: a
    function of the distance along the side giving where the edge is expected (px across); the edge is then looked
    for only within `half` px of it (used to follow one edge of several along a long line)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    d = (p1 - p0) / L
    n = np.array([-d[1], d[0]])
    ts = np.arange(0.1 * L, 0.9 * L, 2.0)
    ss = np.arange(-SEARCH, SEARCH + 0.01, 0.5)
    P = p0[None, None, :] + ts[:, None, None] * d + ss[None, :, None] * n
    B = ndi.map_coordinates(gray, [P[..., 1].ravel(), P[..., 0].ravel()], order=1, cval=np.nan).reshape(
        len(ts), len(ss)
    )
    G = np.gradient(ndi.gaussian_filter1d(B, 1.0, axis=1), axis=1)
    good_rows = ~np.isnan(G).any(1)
    # polarity: the sign of the strongest gradient along most of the side (dark-to-light or light-to-dark)
    pol = np.sign(np.median(G[good_rows][np.arange(good_rows.sum()), np.argmax(np.abs(G[good_rows]), 1)]))

    def peaks(win_centre=None, half=None):
        out = []
        for i in np.where(good_rows)[0]:
            gi = pol * G[i]
            if win_centre is not None:
                gi = np.where(np.abs(ss - win_centre[i]) <= half, gi, -np.inf)
            j = int(np.argmax(gi))
            if j <= 0 or j >= len(ss) - 1 or not np.isfinite(gi[j - 1] + gi[j + 1]) or gi[j] <= 0:
                continue
            a, b, c = gi[j - 1], gi[j], gi[j + 1]
            den = a - 2 * b + c
            out.append((i, ss[j] + (0.0 if den == 0 else 0.5 * (a - c) / den) * 0.5, b))
        return np.array(out)

    if expect is not None:
        pk = peaks(np.asarray(expect(ts), float), half)
        if len(pk) == 0:
            return np.zeros((0, 2))
        strong = pk[:, 2] > 0.25 * np.median(pk[:, 2])  # no edge in the window: noise peaks are weak
        return np.array([p0 + ts[int(i)] * d + s * n for i, s, _ in pk[strong]])
    pk = peaks()
    if len(pk) < 20:
        return np.zeros((0, 2))
    # dominant straight edge by consensus (a glare or a second edge nearby takes only part of the side)
    rng = np.random.default_rng(1)
    best, best_n = None, -1
    for _ in range(300):
        i, j = rng.choice(len(pk), 2, replace=False)
        if pk[i, 0] == pk[j, 0]:
            continue
        sl = (pk[j, 1] - pk[i, 1]) / (ts[int(pk[j, 0])] - ts[int(pk[i, 0])])
        pred = pk[i, 1] + sl * (ts[pk[:, 0].astype(int)] - ts[int(pk[i, 0])])
        nin = int((np.abs(pk[:, 1] - pred) < 1.5).sum())
        if nin > best_n:
            best, best_n = (pk[i, 1], sl, ts[int(pk[i, 0])]), nin
    centre = best[0] + best[1] * (ts - best[2])
    pk = peaks(centre, 3.0)  # re-measure close to that edge only
    return np.array([p0 + ts[int(i)] * d + s * n for i, s, _ in pk])


def _correlation_time(r):
    """How many neighbouring edge points share one independent error: 1 + 2 sum of the residuals' autocorrelation over
    the initial positive lags (the edge's residual pattern, from pixel aliasing, print roughness or JPEG blocks, runs
    over several points; counting every point as independent made the angle errors 3-4x too small on short sides)."""
    n = len(r)
    if n < 8:
        return 1.0
    r = r - r.mean()
    v = float(r @ r)
    if v <= 0:
        return 1.0
    tau = 1.0
    for k in range(1, n // 4):
        rho = float(r[:-k] @ r[k:]) / v
        if rho <= 0:
            break
        tau += 2 * rho
    return tau


def _tls_line(x):
    """Total least squares line through points (normalised coords): homogeneous line l (l . [x, y, 1] = 0), the
    angle's rms error (rad) and the offset's rms error."""
    m = x.mean(0)
    u, s, vt = np.linalg.svd(x - m)
    dirn, nrm = vt[0], vt[1]
    r = (x - m) @ nrm
    keep = np.ones(len(x), bool)
    for _ in range(4):  # robust: drop points > 4 sigma (MAD) off the line (a corner, a scratch)
        sig = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
        new = np.abs(r - np.median(r[keep])) < max(4 * sig, 1e-9)
        if (new == keep).all():
            break
        keep = new
        m = x[keep].mean(0)
        u, s, vt = np.linalg.svd(x[keep] - m)
        dirn, nrm = vt[0], vt[1]
        r = (x - m) @ nrm
    rk = r[keep]
    sig = np.std(rk, ddof=2) if keep.sum() > 3 else 0.0
    span = np.ptp((x[keep] - m) @ dirn)
    n_eff = keep.sum() / _correlation_time(rk[np.argsort((x[keep] - m) @ dirn)])
    ang_err = sig / max(span, 1e-12) * np.sqrt(12.0 / max(n_eff, 1))
    off_err = sig / np.sqrt(max(n_eff, 1))
    l = np.array([nrm[0], nrm[1], -nrm @ m])
    return l, ang_err, off_err, int(keep.sum()), m, dirn


def _normal_from_lines(lines):
    """Four edge lines (in corner order) -> unit plane normal (camera frame), oriented toward the camera."""
    va = np.cross(lines[0], lines[2])
    vb = np.cross(lines[1], lines[3])
    l = np.cross(va, vb)
    n = l / np.linalg.norm(l)
    return n if n[2] < 0 else -n


def plane_from_rectangles(photo, camera, rectangles, tol_deg=0.02, n_mc=300, seed=0) -> Plane:
    """Screen plane orientation from one or more marked rectangles (each 4 corners in order, full-frame px).
    tol_deg: how far each side may be from a true rectangle's side (a print: ~0.02 deg; a window frame: more); it is
    added to the edge-fit errors in the Monte Carlo that gives the normal's error."""
    gray = photo.rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    size = (photo.rgb.shape[1], photo.rgb.shape[0])
    rng = np.random.default_rng(seed)
    normals, errs, per, notes = [], [], [], []
    for k, quad in enumerate(rectangles):
        quad = np.asarray(quad, float)
        fits, raw = [], []
        for i in range(4):
            pts = _edge_points(gray, quad[i], quad[(i + 1) % 4])
            if len(pts) < 20:
                raise RuntimeError(f"rectangle {k + 1}, side {i + 1}: edge not found near the marked corners")
            raw.append(pts)
            fits.append(_tls_line(camera.undistort(pts, size)))
        lines = [f[0] for f in fits]
        n0 = _normal_from_lines(lines)
        # Monte Carlo over the edge-fit errors (angle and offset of each side)
        mc = []
        for _ in range(n_mc):
            lp = []
            for l, ae, oe, _, m, _dirn in fits:
                a = np.arctan2(l[1], l[0]) + rng.normal(0, np.hypot(ae, np.radians(tol_deg)))
                nr = np.array([np.cos(a), np.sin(a)])
                mm = m + rng.normal(0, oe) * nr
                lp.append(np.array([nr[0], nr[1], -nr @ mm]))
            mc.append(_normal_from_lines(lp))
        mc = np.array(mc)
        e = mc[:, :2].std(0)
        normals.append(n0)
        errs.append(e)
        per.append(dict(normal=n0.tolist(), err=e.tolist(), edge_points=[f[3] for f in fits], raw_edges=raw, size=size))
    n, err = _combine_normals(normals, errs)
    if len(normals) > 1:
        N = np.array(normals)
        notes.append("rectangles' normals differ by %.3f / %.3f deg (x / y)" % tuple(np.degrees(np.ptp(N[:, :2], 0))))
    tilt = (float(np.degrees(np.arctan2(n[0], -n[2]))), float(np.degrees(np.arctan2(n[1], -n[2]))))
    return Plane(normal=n, normal_err=err, tilt_deg=tilt, per_rectangle=per, notes=notes)


def _combine_normals(normals, errs):
    W = np.array([1.0 / np.maximum(e, 1e-9) ** 2 for e in errs])
    N = np.array(normals)
    nxy = (W * N[:, :2]).sum(0) / W.sum(0)
    err = 1.0 / np.sqrt(W.sum(0))
    if len(N) > 1:
        spread = N[:, :2].std(0, ddof=1) / np.sqrt(len(N))
        err = np.hypot(err, spread)  # rectangles disagree more than their fits say: carry the spread
    nz = -np.sqrt(max(1 - (nxy**2).sum(), 0.0))
    return np.array([nxy[0], nxy[1], nz]), err


def normal_with_lens(plane: Plane, camera, k_scale: float) -> np.ndarray:
    """The plane's normal refitted from its stored edge points with the lens distortion scaled by k_scale (the lens
    term of the budget moves the square's fit as well as the spots and the string). A typed plane is returned as is."""
    per = [r for r in plane.per_rectangle if "raw_edges" in r]
    if not per or len(per) != len(plane.per_rectangle):
        return plane.normal
    normals = [
        _normal_from_lines([_tls_line(camera.undistort(p, r["size"], k_scale))[0] for p in r["raw_edges"]]) for r in per
    ]
    return _combine_normals(normals, [np.asarray(r["err"]) for r in per])[0]


def rotation_to_face(normal) -> np.ndarray:
    """Rotation R (3x3) of the camera frame so that the screen normal points straight back along -z: the face-on
    view. Minimal rotation (no roll about the optical axis), so the image directions are kept."""
    a = np.asarray(normal, float) / np.linalg.norm(normal)
    b = np.array([0.0, 0.0, -1.0])
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), a @ b
    if s < 1e-15:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s**2)


def face_on(x_norm, R, f_px) -> np.ndarray:
    """Undistorted normalised coordinates -> face-on view coordinates (px at the focal length f)."""
    x = np.atleast_2d(x_norm)
    P = np.c_[x, np.ones(len(x))] @ R.T
    return P[:, :2] / P[:, 2:3] * f_px
