"""Screen (wall) orientation from straight lines in a photo: vanishing points of the horizontal and the vertical line
families (mortar courses and head joints, panel edges, conduits, strings, ...).

Parallel 3-D lines meet at one vanishing point wherever they are, so the horizontal family gives the wall's
horizontal direction d_h and the vertical family the vertical d_v; the normal is d_h x d_v (exact for a vertical
wall; a leaning wall mixes the lean into the rotation about the horizontal axis, which matters least). No scale is
needed. Segments: OpenCV's line segment detector; each family by RANSAC on segment pairs, refined by a
length-weighted robust fit of the segments' directions; the uncertainty by bootstrapping the segments.

Angles: rotation of the normal about the vertical (image y) axis, atan2(n_x, n_z), and about the horizontal (image
x) axis, atan2(n_y, n_z); camera frame x right, y down, z forward.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares


def normal_angles(n) -> tuple[float, float]:
    """(about vertical, about horizontal) in degrees for a normal pointing away from the camera."""
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n) * (1 if n[2] > 0 else -1)
    return float(np.degrees(np.arctan2(n[0], n[2]))), float(np.degrees(np.arctan2(n[1], n[2])))


def normal_from_angles(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    n = np.array([np.tan(np.radians(yaw_deg)), np.tan(np.radians(pitch_deg)), 1.0])
    return n / np.linalg.norm(n)


def segments(gray: np.ndarray, size) -> np.ndarray:
    """Line segments (N, 4: x1, y1, x2, y2) in full-frame pixels of a grey uint8 image at any scale."""
    k = size[0] / gray.shape[1]
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(32, 32)).apply(gray)
    s = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(g)[0]
    return np.zeros((0, 4)) if s is None else s.reshape(-1, 4) * k


def _unit(z):
    return np.array([np.sin(z[0]) * np.cos(z[1]), np.sin(z[0]) * np.sin(z[1]), np.cos(z[0])])


class _Family:
    def __init__(self, seg, f, c):
        self.p, self.q = seg[:, :2], seg[:, 2:]
        self.m = (self.p + self.q) / 2 - c
        self.d = self.q - self.p
        self.w = np.hypot(*self.d.T)
        self.f = f
        P = np.c_[self.p - c, np.full(len(seg), f)]
        Q = np.c_[self.q - c, np.full(len(seg), f)]
        ln = np.cross(P, Q)
        self.lines = ln / np.linalg.norm(ln, axis=1)[:, None]

    def dev(self, v, idx=slice(None)):
        """Angle (rad) between each segment and the line from its midpoint to the vanishing direction v
        (homogeneous: continuous for vanishing points at or near infinity)."""
        m, d = self.m[idx], self.d[idx]
        M = np.c_[m, np.full(len(m), self.f)]
        ln = np.cross(M, np.asarray(v, float)[None])  # the image line through the midpoint and the vanishing point
        t = np.c_[ln[:, 1], -ln[:, 0]]  # its direction
        t = t * np.sign(np.sum(t * d, 1))[:, None]
        return np.arctan2(d[:, 0] * t[:, 1] - d[:, 1] * t[:, 0], np.sum(d * t, 1))

    def vanish(self, idx, rng, n_try=2000, tol=0.15):
        idx = np.asarray(idx)
        best = None
        for _ in range(n_try):
            i, j = rng.choice(idx, 2, replace=False)
            v = np.cross(self.lines[i], self.lines[j])
            if np.linalg.norm(v) == 0:
                continue
            v = v / np.linalg.norm(v)
            inl = idx[np.abs(self.dev(v, idx)) < tol]
            sc = self.w[inl].sum()
            if best is None or sc > best[0]:
                best = (sc, v, inl)
        _, v, inl = best
        sw = np.sqrt(self.w[inl])

        def r(z):
            return self.dev(_unit(z), inl) * sw

        v = v * np.sign(v[2]) if abs(v[2]) > 1e-9 else v
        z = least_squares(r, [np.arccos(np.clip(v[2], -1, 1)), np.arctan2(v[1], v[0])], loss="huber", f_scale=0.05,
                          xtol=1e-12, ftol=1e-12, gtol=1e-12).x
        return _unit(z), inl


def wall_normal(gray: np.ndarray, f_px: float, size, *, region=None, n_boot: int = 30, seed: int = 0,
                settings=((60.0, 20.0), (100.0, 20.0), (60.0, 12.0), (150.0, 12.0))) -> dict:
    """Wall normal from straight lines, repeated for several segment selections (settings: (min length px, max tilt
    deg) pairs; the first is the result). sd = bootstrap sd (first setting) and the spread between the settings in
    quadrature: a far vanishing point (narrow lens, nearly frontal wall) shows up as a large sd."""
    seg = segments(gray, size)
    runs = [_wall_normal(seg, f_px, size, region=region, min_len_px=settings[0][0], max_tilt_deg=settings[0][1],
                         n_boot=n_boot, seed=seed)]
    for a, b in settings[1:]:  # a selection with too few segments is skipped
        try:
            runs.append(_wall_normal(seg, f_px, size, region=region, min_len_px=a, max_tilt_deg=b, n_boot=0, seed=seed))
        except ValueError:
            pass
    out = runs[0]
    a = np.array([[r["about_vertical_deg"], r["about_horizontal_deg"]] for r in runs])
    spread = a.std(0, ddof=1) if len(a) > 1 else np.zeros(2)
    out["boot_sd_deg"] = out["sd_deg"]
    out["settings_spread_deg"] = tuple(float(x) for x in spread)
    out["sd_deg"] = tuple(float(np.hypot(b, s)) for b, s in zip(out["boot_sd_deg"], spread))
    out["settings"] = [(r["about_vertical_deg"], r["about_horizontal_deg"]) for r in runs]
    return out


def _wall_normal(seg, f_px: float, size, *, region=None, max_tilt_deg: float = 20.0,
                 min_len_px: float = 60.0, n_boot: int = 30, seed: int = 0) -> dict:
    """Wall normal from the vanishing points of near-horizontal and near-vertical segments.

    gray: grey uint8 image (any scale; e.g. a block's mean photo). size: full-frame (width, height), the frame f_px
    refers to. region: optional (x0, x1, y0, y1) in full-frame pixels; segments outside are ignored.
    Returns normal (pointing away from the camera), its angles about the vertical / horizontal axes with bootstrap
    sd, the angle between the two vanishing directions (90 for a rectangular grid if f is right), segment counts.
    """
    c = np.array([size[0] / 2.0, size[1] / 2.0])
    fam = _Family(seg, f_px, c)
    mid = fam.m + c
    ang = np.degrees(np.arctan2(fam.d[:, 1], fam.d[:, 0])) % 180
    ok = fam.w >= min_len_px
    if region is not None:
        x0, x1, y0, y1 = region
        ok &= (mid[:, 0] > x0) & (mid[:, 0] < x1) & (mid[:, 1] > y0) & (mid[:, 1] < y1)
    hz = np.flatnonzero(ok & ((ang < max_tilt_deg) | (ang > 180 - max_tilt_deg)))
    vt = np.flatnonzero(ok & (np.abs(ang - 90) < max_tilt_deg))
    if len(hz) < 8 or len(vt) < 8:
        raise ValueError(f"too few line segments for the wall orientation ({len(hz)} horizontal, {len(vt)} vertical)")
    rng = np.random.default_rng(seed)

    def solve(h, v):
        dh, ih = fam.vanish(h, rng)
        dv, iv = fam.vanish(v, rng)
        n = np.cross(dh, dv)
        n = n / np.linalg.norm(n) * (1 if n[2] > 0 else -1)
        return n, dh, dv, ih, iv

    n, dh, dv, ih, iv = solve(hz, vt)
    boot = []
    for _ in range(n_boot):
        nb = solve(rng.choice(ih, len(ih)), rng.choice(iv, len(iv)))[0]
        boot.append(normal_angles(nb))
    boot = np.array(boot) if boot else np.zeros((2, 2))
    yaw, pitch = normal_angles(n)
    return dict(
        normal=n,
        about_vertical_deg=yaw,
        about_horizontal_deg=pitch,
        sd_deg=(float(boot[:, 0].std()), float(boot[:, 1].std())),
        orthogonality_deg=float(np.degrees(np.arccos(min(1.0, abs(dh @ dv))))),
        n_segments=(len(ih), len(iv)),
        length_px=(float(fam.w[ih].sum()), float(fam.w[iv].sum())),
    )


def combine(estimates) -> tuple[np.ndarray, tuple[float, float]]:
    """Inverse-variance combination of normal estimates [(normal, (sd about vertical, sd about horizontal)), ...] in
    the two angles. Returns the normal and the combined sds (deg)."""
    a = np.array([normal_angles(n) for n, _ in estimates])
    w = 1.0 / np.square(np.array([s for _, s in estimates], float))
    m = np.sum(w * a, 0) / np.sum(w, 0)
    return normal_from_angles(*m), tuple(float(x) for x in 1.0 / np.sqrt(np.sum(w, 0)))
