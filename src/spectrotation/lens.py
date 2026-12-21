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


def line_points(photo, p0, p1, kind="edge") -> np.ndarray:
    """Sub-pixel points (full-frame px) along the marked line: kind 'edge' (light/dark boundary) or 'dark' (a thin
    dark line such as a string)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    gray = photo.rgb.mean(-1)
    out = []
    for i in range(N_SEG):
        a = p0 + (p1 - p0) * i / N_SEG
        b = p0 + (p1 - p0) * (i + 1) / N_SEG
        if kind == "edge":
            pts = rectify._edge_points(gray, a, b)
        else:
            tr = strings.trace(photo, a, b)
            g = tr.ch.get("G", {})
            nrm = np.array([-tr.d[1], tr.d[0]])
            pts = (
                tr.c[None, :] + np.asarray(g.get("t", []))[:, None] * tr.d + np.asarray(g.get("s", []))[:, None] * nrm
                if len(g.get("t", []))
                else np.zeros((0, 2))
            )
        if len(pts):
            out.append(pts)
    return np.vstack(out) if out else np.zeros((0, 2))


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
