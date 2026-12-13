"""Camera motion between photos, from the static scene.

Patches on a regular grid are phase-correlated against the reference photo (high-passed log intensity, so room
lights on/off mostly cancel); patches with laser light are dropped. A homography is fitted robustly per photo; patches
that are noisy in most photos are dropped; then a pure camera-rotation model H = K' R K^-1 (3 angles + a focal-length
scale for focus breathing) is fitted. If the camera only rotated, the screen and the scene map with the same H, so
spot positions can be moved into the reference photo's pixels with it.

A photo taken from another camera position (the middle of the frame moved more than COARSE_PX) is first brought
close to the reference by a wall homography from feature matches (SIFT + RANSAC at 1/4 scale), and the patches are
then phase-correlated on that warped photo. The screen is the wall, a plane, so the full homography maps the
spectrum exactly for any camera move (up to texture off the wall plane, STATUS 31 of 12-11); the camera-rotation
model does not apply to a moved camera, so for those photos H_rot = H (Registration.moved).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from skimage.registration import phase_cross_correlation

from . import filters as flt
from .io import load

HW, STEP = 112, 160  # patch half width and grid step, full-frame px
MIN_PATCHES = 20  # fewer good patches: the photo is not registered
MAX_ROT_RMS = 2.0  # px; patches fitting the camera-rotation model worse than this: the camera moved (homography used)
MAX_MOVED_RMS = 2.0  # px; a moved photo whose patches fit the wall homography worse than this is not registered
COARSE_PX = 30.0  # px: a coarse match moving the middle of the frame further (median) is a moved camera (patches
# follow ~20 px; unmoved cameras: <= 14 px on the darkest 12-11 frames, moved: 170-760 px)
LASER_MAX = 8.0  # a patch with more laser signal than this is not used


def apply_h(H, xy) -> np.ndarray:
    """Apply a 3x3 homography to (N, 2) points."""
    xy = np.atleast_2d(np.asarray(xy, float))
    q = np.c_[xy, np.ones(len(xy))] @ np.asarray(H).T
    return q[:, :2] / q[:, 2:]


def full_frame_rgb(path, size) -> np.ndarray:
    """RGB at the full-frame size (re-saved photos resampled: registration only, never for spot positions)."""
    ph = load(path, full_size=size)
    if ph.resaved:
        return np.asarray(
            Image.fromarray(np.clip(ph.rgb, 0, 255).astype(np.uint8)).resize(size, Image.LANCZOS), np.float32
        )
    return ph.rgb


def prep(rgb, channel="green"):
    """Grey, high-passed image for registration, with the laser spectrum masked out."""
    g = np.log1p(flt.gaussian(rgb.mean(2), 1.2))
    hp = g - flt.gaussian(g, 8)
    r, gg, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    las = {"green": gg - 0.5 * (r + b), "red": r - 0.5 * (gg + b), "blue": b - 0.5 * (r + gg)}[channel]
    las = flt.gaussian(las, 3)
    las = las - flt.gaussian(las, 50)  # spots and speckle, not the smooth glow lighting the whole wall
    return hp, flt.maximum(las, 25)


def _patch(hp, x, y):
    p = hp[y - HW : y + HW, x - HW : x + HW]
    return p / (p.std() + 1e-9)


def fit_h(src, dst, w=None) -> np.ndarray:
    """Weighted DLT homography src -> dst (normalised coordinates)."""

    def norm(p):
        m = p.mean(0)
        s = np.sqrt(2) / np.sqrt(((p - m) ** 2).sum(1).mean())
        return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])

    T1, T2 = norm(src), norm(dst)
    a, b = apply_h(T1, src), apply_h(T2, dst)
    w = np.ones(len(src)) if w is None else w
    A = []
    for (x, y), (u, v), wi in zip(a, b, w):
        A.append(wi * np.array([-x, -y, -1, 0, 0, 0, u * x, u * y, u]))
        A.append(wi * np.array([0, 0, 0, -x, -y, -1, v * x, v * y, v]))
    Hn = np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)
    H = np.linalg.inv(T2) @ Hn @ T1
    return H / H[2, 2]


def robust_h(src, dst, n_iter=8):
    """Homography from patch positions, refitted with outlying patches down-weighted."""
    disp = src - dst
    w = (np.hypot(*(disp - np.median(disp, 0)).T) < 4.0).astype(float)
    if w.sum() < 8:  # noisy photo / camera moved: start from all patches instead (a poor fit shows up in the rms)
        w = np.ones(len(src))
    for _ in range(n_iter):
        H = fit_h(src, dst, np.sqrt(w))
        r = np.hypot(*(apply_h(H, src) - dst).T)
        if (w > 0).sum() < 8:
            break
        s = 1.4826 * np.median(r[w > 0]) + 1e-3
        w = np.where(r < 2.0 * s, 1.0, 2.0 * s / np.maximum(r, 1e-9)) * (r < 6 * s) * (w > 0)
    return H, r, w > 0


def rotation_model(src, dst, keep, f_px, size, wts=None):
    """Camera-rotation homography K R K^-1 fitted to the patch positions; returns it with the angles."""
    cx, cy = size[0] / 2, size[1] / 2

    def H_of(p):
        ax, ay, az, ds = p
        Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
        Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
        Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
        K1 = np.array([[f_px, 0, cx], [0, f_px, cy], [0, 0, 1]])
        K2 = np.array([[f_px * (1 + ds), 0, cx], [0, f_px * (1 + ds), cy], [0, 0, 1]])
        return K2 @ Rz @ Ry @ Rx @ np.linalg.inv(K1)

    wt = np.ones(len(src)) if wts is None else wts
    fun = lambda p: ((apply_h(H_of(p), src[keep]) - dst[keep]) * np.sqrt(wt[keep])[:, None]).ravel()
    sol = least_squares(fun, np.zeros(4), loss="huber", f_scale=0.3)
    return H_of(sol.x), sol.x, np.hypot(*(apply_h(H_of(sol.x), src) - dst).T)


@dataclass
class Registration:
    """One photo registered to the reference: full homography H, camera-rotation model H_rot and its
    angles (deg), focal-length change (ppm), patches used, and the rms of each model (px)."""

    H: np.ndarray  # photo -> reference pixels, full homography
    H_rot: np.ndarray  # photo -> reference pixels, camera-rotation model (used)
    angles_deg: np.ndarray  # camera tilt, pan, roll vs the reference
    focal_ppm: float
    n_patches: int
    rms_h: float
    rms_rot: float
    moved: bool = False  # registered across a camera move: coarse feature homography first, H_rot = H


def _small_grey(rgb, scale=0.25):
    import cv2

    g = cv2.resize(rgb.mean(2).astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(2.0, (16, 16)).apply(g)


def coarse_h(ref_small, rgb, scale=0.25, min_inliers=25):
    """Photo -> reference pixels from SIFT matches on 1/4-scale images (RANSAC); None if too few matches."""
    import cv2

    sift = cv2.SIFT_create(6000)
    ka, da = sift.detectAndCompute(ref_small, None)
    kb, db = sift.detectAndCompute(_small_grey(rgb, scale), None)
    if da is None or db is None or len(ka) < min_inliers or len(kb) < min_inliers:
        return None
    m = cv2.BFMatcher().knnMatch(db, da, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < min_inliers:
        return None
    src = np.float32([kb[x.queryIdx].pt for x in good]) / scale
    dst = np.float32([ka[x.trainIdx].pt for x in good]) / scale
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 8.0)
    if H is None or inl is None or inl.sum() < min_inliers:
        return None
    return H / H[2, 2]


def _moved_px(Hc, W, H) -> float:
    """How far the coarse homography moves the middle 60 % of the frame (median over a grid, px). Not the corners:
    on dark, soft frames the coarse fit is loose at the corners (100-200 px there for a camera that did not move,
    cam2 B 12-11), while the middle, where the matched features are, moves a few px; a real move (cam1 across the
    break) moves the middle ~750 px, a camera still settling (cam2 B IMG_7918) ~170 px."""
    gx, gy = np.meshgrid(np.linspace(0.2 * W, 0.8 * W, 7), np.linspace(0.2 * H, 0.8 * H, 5))
    mid = np.c_[gx.ravel(), gy.ravel()]
    return float(np.median(np.linalg.norm(apply_h(Hc, mid) - mid, axis=1)))


def register(paths, reference, f_px: float, size, channel: str = "green", min_good_frac: float = 2 / 3) -> dict:
    """Registration of every photo to the reference photo: {name: Registration}. Photos are read one at a time."""
    names = [p.stem for p in map(_P, paths)]
    ref_name = _P(reference).stem
    ref_rgb = full_frame_rgb(reference, size)
    ref_hp, ref_las = prep(ref_rgb, channel)
    ref_small = _small_grey(ref_rgb)
    del ref_rgb
    W, H = size
    grid = [(x, y) for y in range(HW + 20, H - HW - 20, STEP) for x in range(HW + 20, W - HW - 20, STEP)]
    tex = np.array([ref_hp[y - HW : y + HW, x - HW : x + HW].std() for x, y in grid])
    las = np.array([ref_las[y - HW : y + HW, x - HW : x + HW].max() for x, y in grid])
    cand = np.array([c for c, t, l in zip(grid, tex, las) if t > np.percentile(tex, 25) and l < LASER_MAX], float)
    SRC = np.full((len(paths), len(cand), 2), np.nan)
    moved = np.zeros(len(paths), bool)
    for i, p in enumerate(paths):
        if names[i] == ref_name:
            SRC[i] = cand
            continue
        rgb = full_frame_rgb(p, size)
        Hc = coarse_h(ref_small, rgb)
        if Hc is not None and _moved_px(Hc, W, H) > COARSE_PX:
            import cv2

            moved[i] = True
            rgb = cv2.warpPerspective(rgb, Hc, (W, H), flags=cv2.INTER_LINEAR)
        hp, lz = prep(rgb, channel)
        del rgb
        for j, (x, y) in enumerate(cand.astype(int)):
            if lz[y - HW : y + HW, x - HW : x + HW].max() >= LASER_MAX:
                continue
            sh, _, _ = phase_cross_correlation(
                _patch(ref_hp, x, y), _patch(hp, x, y), upsample_factor=50, normalization=None
            )
            SRC[i, j] = (x - sh[1], y - sh[0])
        if moved[i]:  # found in the warped photo: back to the photo's own pixels
            ok = np.isfinite(SRC[i, :, 0])
            SRC[i, ok] = apply_h(np.linalg.inv(Hc), SRC[i, ok])
    others = [i for i, n in enumerate(names) if n != ref_name]
    R1 = np.full((len(paths), len(cand)), np.nan)
    for i in others:
        ok = np.isfinite(SRC[i, :, 0])
        _, r, keep = robust_h(SRC[i, ok], cand[ok])
        rr = np.full(len(cand), np.nan)
        rr[ok] = np.where(keep, r, np.nan)
        R1[i] = rr
    with warnings.catch_warnings():  # a patch found in no photo gives NaN (rejected below)
        warnings.simplefilter("ignore", RuntimeWarning)
        psig = np.sqrt(np.nanmedian(R1[others] ** 2, axis=0))
    good = (np.isfinite(R1[others]).sum(0) >= max(1, int(round(min_good_frac * len(others))))) & (psig < 0.6)
    out = {}
    for i, n in enumerate(names):
        if n == ref_name:
            out[n] = Registration(np.eye(3), np.eye(3), np.zeros(3), 0.0, int(good.sum()), 0.0, 0.0)
            continue
        ok = good & np.isfinite(SRC[i, :, 0])
        if ok.sum() < MIN_PATCHES:
            bad = np.full((3, 3), np.nan)  # not registered: the photo's spots cannot be compared
            out[n] = Registration(bad, bad, np.full(3, np.nan), float("nan"), int(ok.sum()), float("nan"),
                                  float("nan"), bool(moved[i]))
            continue
        src, dst = SRC[i, ok], cand[ok]
        Hm, r, keep = robust_h(src, dst)
        rms_h = float(np.sqrt(np.mean(r[keep] ** 2)))
        if keep.sum() < MIN_PATCHES:  # too few patches left after the outliers (12-11 cam2 B IMG_7917: 9 of 347,
            bad = np.full((3, 3), np.nan)  # a camera still settling): not registered, whether it moved or not
            out[n] = Registration(bad, bad, np.full(3, np.nan), float("nan"), int(keep.sum()), rms_h, float("nan"),
                                  bool(moved[i]))
            continue
        if moved[i] and rms_h > MAX_MOVED_RMS:
            bad = np.full((3, 3), np.nan)  # the wall did not match across the move (refocus, exposure): not used
            out[n] = Registration(bad, bad, np.full(3, np.nan), float("nan"), int(keep.sum()), rms_h, rms_h, True)
            continue
        if moved[i]:  # a moved camera: the wall homography (the rotation model does not apply)
            out[n] = Registration(Hm, Hm, np.full(3, np.nan), float("nan"), int(keep.sum()), rms_h, rms_h, True)
            continue
        Hr, prm, rr = rotation_model(src, dst, keep, f_px, size, 1.0 / (psig[ok] ** 2 + 0.05**2))
        rms_rot = float(np.sqrt(np.mean(rr[keep] ** 2)))
        if rms_rot > MAX_ROT_RMS:  # the camera did not only rotate (moved a little, e.g. still settling, and the coarse
            if rms_h > MAX_MOVED_RMS:  # match missed it: 12-11 cam2 B IMG_7917, 78 px): a moved camera, as above
                bad = np.full((3, 3), np.nan)
                out[n] = Registration(bad, bad, np.full(3, np.nan), float("nan"), int(keep.sum()), rms_h, rms_rot, True)
            else:
                out[n] = Registration(Hm, Hm, np.full(3, np.nan), float("nan"), int(keep.sum()), rms_h, rms_h, True)
            continue
        out[n] = Registration(
            Hm,
            Hr,
            np.degrees(prm[:3]),
            float(prm[3] * 1e6),
            int(keep.sum()),
            rms_h,
            float(np.sqrt(np.mean(rr[keep] ** 2))),
        )
    return out


def _P(p):
    from pathlib import Path

    return Path(p)
