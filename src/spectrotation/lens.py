"""Lens distortion from lines that are straight in the world (a straightedge, a door edge, the string itself).

Use it when no preset fits, e.g. for raw files (the camera's JPEGs are corrected in the camera, the raw is not). Mark
each line by its two ends; the edge (or the dark line) is found along it in short segments, so a curved image of a
straight line is followed. k1 (and k2 with --k2) is the value that makes every line straightest, with f fixed (the
angle measurement hardly depends on f). Lines far from the centre carry the information: r^2 weights the effect.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from . import rectify, strings
from .camera import Camera

N_SEG = 8  # segments per line: short enough that each is straight to well under a pixel


def _segment_points(photo, gray, a, b, kind, expect=None, half=2.0):
    if kind == "edge":
        return rectify._edge_points(gray, a, b, expect, half)
    tr = strings.trace(photo, a, b)
    g = tr.ch.get("G", {})
    nrm = np.array([-tr.d[1], tr.d[0]])
    if not len(g.get("t", [])):
        return np.zeros((0, 2))
    pts = tr.c[None, :] + np.asarray(g["t"])[:, None] * tr.d + np.asarray(g["s"])[:, None] * nrm
    u = (pts - a) @ (b - a) / ((b - a) @ (b - a))
    return pts[(u >= 0) & (u < 1)]  # the tracer follows the whole line through a and b: this segment only


def _consensus_curve(nodes):
    """The smooth curve (quadratic, across vs along: the image of a straight line bends gently) through most of the
    segments' (t, s) medians: exhaustive over 3-node subsets, inliers within 1.5 px, refit on the inliers (a cubic
    is flexible enough to weave between two parallel edges). Returns polynomial coefficients and the inliers."""
    from itertools import combinations

    nodes = np.asarray(nodes, float)
    deg = min(2, len(nodes) - 1)
    best, best_in = None, None
    for sub in combinations(range(len(nodes)), deg + 1):
        c = np.polyfit(nodes[list(sub), 0] / 1000.0, nodes[list(sub), 1], deg)
        inl = np.abs(np.polyval(c, nodes[:, 0] / 1000.0) - nodes[:, 1]) < 1.5
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = c, inl
    if best_in.sum() > deg + 1:
        best = np.polyfit(nodes[best_in, 0] / 1000.0, nodes[best_in, 1], min(deg, int(best_in.sum()) - 1))
    return best, best_in


def line_points(photo, p0, p1, kind="edge", follow=2.0) -> np.ndarray:
    """Sub-pixel points (full-frame px) along the marked line: kind 'edge' (light/dark boundary) or 'dark' (a thin
    dark line such as a string). Found in N_SEG segments; then one edge is followed through all of them: the curve
    through most segments is found, and every segment is measured again within `follow` px of it (otherwise a
    segment can lock onto a second, parallel edge nearby, e.g. a window's glass and its frame)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    gray = photo.rgb.mean(-1)
    L = np.linalg.norm(p1 - p0)
    D = (p1 - p0) / L
    Nn = np.array([-D[1], D[0]])
    segs = [(p0 + (p1 - p0) * i / N_SEG, p0 + (p1 - p0) * (i + 1) / N_SEG) for i in range(N_SEG)]
    first = [_segment_points(photo, gray, a, b, kind) for a, b in segs]
    nodes = [(float(np.median((P - p0) @ D)), float(np.median((P - p0) @ Nn))) for P in first if len(P) >= 5]
    if not follow or len(nodes) < 3:
        return np.vstack([P for P in first if len(P)]) if any(len(P) for P in first) else np.zeros((0, 2))
    coef, _ = _consensus_curve(nodes)
    out = []
    for i, (a, b) in enumerate(segs):
        t0 = L * i / N_SEG
        P = _segment_points(photo, gray, a, b, kind, lambda t, t0=t0: np.polyval(coef, (t + t0) / 1000.0), follow)
        if kind != "edge" and len(P):  # the tracer has its own window: keep the points near the followed line
            P = P[np.abs((P - p0) @ Nn - np.polyval(coef, ((P - p0) @ D) / 1000.0)) <= follow]
        if len(P):
            out.append(P)
    return np.vstack(out) if out else np.zeros((0, 2))


def lines_figure(photo, lines, fit, title="Lens from straight lines"):
    """Left: the photo with the points found along each line (check that each follows one edge). Right: each line's
    distance from straight (px) along it, before (grey) and after (navy) the fitted lens."""
    import matplotlib.pyplot as plt

    from . import style

    size = (photo.rgb.shape[1], photo.rgb.shape[0])
    k = max(1, int(max(photo.rgb.shape[:2]) // 1500))
    img = photo.rgb[::k, ::k]
    img = np.clip(img / max(np.percentile(img, 99.5), 1e-3), 0, 1) ** 0.6  # brightened to see the lines
    with style.context():
        fig = plt.figure(figsize=(10, 4.6))
        ax = fig.add_axes([0.02, 0.06, 0.42, 0.86])
        ax.imshow(img)
        for j, P in enumerate(lines):
            ax.plot(P[:, 0] / k, P[:, 1] / k, ".", ms=1.5, color="#c23b22")
            ax.text(P[0, 0] / k, P[0, 1] / k, f" {j + 1}", color="#c23b22", fontsize=9)
        ax.set_axis_off()
        ax.set_title("points found along each line", fontsize=10, loc="left")
        bx = fig.add_axes([0.53, 0.14, 0.44, 0.74])
        off = 0.0
        for j, P in enumerate(lines):
            for cam, col in ((Camera(f_px=fit["camera"].f_px), "#9a9a9a"), (fit["camera"], "#1b3a6b")):
                x = cam.undistort(P, size) * cam.f_px
                m = x.mean(0)
                _, _, vt = np.linalg.svd(x - m, full_matrices=False)
                t = (x - m) @ vt[0]
                o = np.argsort(t)
                bx.plot(t[o], ((x - m) @ vt[1])[o] + off, ".", ms=1.5, color=col)
            bx.text(t.max(), off, f" {j + 1}", va="center", fontsize=9)
            off -= 6.0
        bx.set_xlabel("along the line (px)")
        bx.set_ylabel("distance from straight (px; lines offset by 6)")
        bx.set_title(f"{title}: k1 {fit['k1']:.5f} (grey: no lens model, navy: fitted)", fontsize=10, loc="right")
    return fig


def _resid(lines, cam: Camera, size):
    """Perpendicular distances (px) of each line's undistorted points from that line's best straight line."""
    r = []
    for P in lines:
        x = cam.undistort(P, size) * cam.f_px
        m = x.mean(0)
        _, _, vt = np.linalg.svd(x - m, full_matrices=False)
        r.append((x - m) @ vt[1])
    return np.concatenate(r)


def fit_lens(lines, size, f_px, k2=False, base: Camera | None = None, clip=4.0) -> dict:
    """k1 (and k2) that straighten `lines` (list of (n, 2) px arrays) for an image of `size` (w, h). Points further
    than `clip` x the robust rms from their line (stray features found along it) are dropped and the fit repeated;
    the fit with every point is returned too ('k1_all')."""
    first = _fit(lines, size, f_px, k2, base)
    cam = first["camera"]
    kept, n_drop = [], 0
    for P in lines:
        r = _resid([P], cam, size)
        rr = 1.4826 * np.median(np.abs(r - np.median(r)))
        ok = np.abs(r - np.median(r)) < max(clip * rr, 0.3)
        n_drop += int((~ok).sum())
        if ok.sum() >= 20:
            kept.append(P[ok])
    out = _fit(kept, size, f_px, k2, base) if n_drop else first
    out.update(k1_all=first["k1"], n_dropped=n_drop)
    return out


def _fit(lines, size, f_px, k2=False, base: Camera | None = None) -> dict:
    base = base or Camera(f_px=f_px)

    def cam(p):
        return Camera(f_px=f_px, k1=p[0], k2=p[1] if k2 else 0.0, cx=base.cx, cy=base.cy, name=base.name)

    def fun(p):
        return _resid(lines, cam(p), size)

    p0 = [base.k1, base.k2] if k2 else [base.k1]
    sol = least_squares(fun, p0, x_scale=0.01, loss="soft_l1", f_scale=1.0)
    J = sol.jac
    s2 = float(np.sum(sol.fun**2) / max(len(sol.fun) - len(p0), 1))
    cov = np.linalg.pinv(J.T @ J) * s2
    before = _resid(lines, Camera(f_px=f_px), size)
    c = np.array(size) / 2.0
    rmax = max(float(np.max(np.linalg.norm(P - c, axis=1))) for P in lines) / np.linalg.norm(c)
    return dict(
        k1=float(sol.x[0]),
        k2=float(sol.x[1]) if k2 else 0.0,
        k1_err_abs=float(np.sqrt(cov[0, 0])),
        k2_err_abs=float(np.sqrt(cov[1, 1])) if k2 else 0.0,
        rms_before_px=float(np.std(before)),
        rms_after_px=float(np.std(sol.fun)),
        n_points=int(len(sol.fun)),
        n_lines=len(lines),
        reach=rmax,
        camera=cam(sol.x),
    )
