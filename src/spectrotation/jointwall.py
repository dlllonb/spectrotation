"""The wall model from ONE joint fit of all boards (v0.1.5).

Nobody measures where the boards are. One least-squares fit of every board corner in the photo:

    pinhole camera (focal length f, radial k1; principal point at the image centre)
    + the wall plane's pose in the camera frame
    + a rigid in-plane pose (rotation, shift) for every board but the first (which defines the wall frame).

Only each board's printed pattern is used (its square size only sets the scale of the scene, which no angle
depends on). A plane seen by a pinhole camera fixes 7 of a homography's 8 numbers, so the fit measures f when the
camera looks at the wall obliquely, and k1 from the boards spread across the frame. Compared with posing each board
alone and averaging the normals (calibrate.calibrate), the boards' relative sizes and positions across the whole
frame constrain the perspective, so a few small boards no longer set the wall's orientation.

The uncertainty of the wall model on an angle is measured by leaving out one board at a time (jackknife:
wall_err), which also catches boards that are not flat or not on the plane; the fit covariance alone assumes
independent corner errors and is usually far smaller.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.optimize import least_squares

from .geometry import Calibration


def _rodrigues(rv) -> np.ndarray:
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(rv, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _project(P, f, k1, c):
    x, y = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
    r2 = x * x + y * y
    return np.c_[f * x * (1 + k1 * r2) + c[0], f * y * (1 + k1 * r2) + c[1]]


def _single_pose(px, obj, f, size):
    import cv2

    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]])
    ok, rv, tv = cv2.solvePnP(np.asarray(obj, float), np.asarray(px, float), K, None)
    return cv2.Rodrigues(rv)[0], tv.ravel()


def fit(boards: dict, f0: float, size, free=("f", "k1")) -> dict:
    """Joint fit. boards: {label: (corners px (N, 2), board points mm (N, 3) with z = 0 or (N, 2))}; f0: starting /
    fixed focal length (px); free: which of "f", "k1" are fitted (the others stay f0 and 0).
    Returns dict(f, k1, normal (away from the camera), point (on the plane), rms_px, per_board_px, f_err, k1_err,
    n_corners)."""
    labels = list(boards)
    data = {b: (np.asarray(px, float), np.c_[np.asarray(o, float)[:, :2], np.zeros(len(o))])
            for b, (px, o) in boards.items()}
    c0 = np.array(size, float) / 2
    nfree = ("f" in free) + ("k1" in free)

    def unpack(x):
        i, f, k1 = 0, f0, 0.0
        if "f" in free:
            f = f0 * (1 + x[i])
            i += 1
        if "k1" in free:
            k1 = x[i]
            i += 1
        R, t = _rodrigues(x[i:i + 3]), x[i + 3:i + 6] * 1000
        i += 6
        poses = {labels[0]: (0.0, 0.0, 0.0)}
        for b in labels[1:]:
            poses[b] = (x[i], x[i + 1] * 100, x[i + 2] * 100)
            i += 3
        return f, k1, R, t, poses

    def wall_points(b, pose):
        th, u, v = pose
        Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        return data[b][1] @ Rz.T + [u, v, 0.0]

    def resid(x):
        f, k1, R, t, poses = unpack(x)
        return np.concatenate([(_project(wall_points(b, poses[b]) @ R.T + t, f, k1, c0) - data[b][0]).ravel()
                               for b in labels])

    import cv2

    R0, t0 = _single_pose(*data[labels[0]], f0, size)
    x0 = [0.0] * nfree + list(cv2.Rodrigues(R0)[0].ravel()) + list(t0 / 1000)
    for b in labels[1:]:
        Rb, tb = _single_pose(*data[b], f0, size)
        ax, pos = R0.T @ Rb[:, 0], R0.T @ (tb - t0)
        x0 += [np.arctan2(ax[1], ax[0]), pos[0] / 100, pos[1] / 100]
    r = least_squares(resid, np.array(x0), method="lm", x_scale="jac", max_nfev=20000)
    f, k1, R, t, _ = unpack(r.x)
    n = R[:, 2] * (1 if R[:, 2] @ t > 0 else -1)
    res = r.fun.reshape(-1, 2)
    per, k = {}, 0
    for b in labels:
        m = len(data[b][0])
        per[b] = float(np.sqrt(np.mean(np.sum(res[k:k + m] ** 2, 1))))
        k += m
    dof = max(len(r.fun) - len(r.x), 1)
    cov = np.linalg.pinv(r.jac.T @ r.jac) * float(r.fun @ r.fun / dof)
    sig = np.sqrt(np.diag(cov))
    return dict(f=float(f), k1=float(k1), normal=n, point=t, rms_px=float(np.sqrt(np.mean(np.sum(res**2, 1)))),
                per_board_px=per, f_err=float(sig[0] * f0) if "f" in free else None,
                k1_err=float(sig[int("f" in free)]) if "k1" in free else None, n_corners=int(len(res)))


def calibration(cal: Calibration, fr: dict) -> Calibration:
    """A copy of cal with the joint fit's f, k1 and wall plane (start, reference photo kept; no alt normals)."""
    return dataclasses.replace(cal, f_px=fr["f"], k1=fr["k1"], board_normal=[float(v) for v in fr["normal"]],
                               board_point=[float(v) for v in fr["point"]], alt_normals={})


def leave_one_out(boards: dict, f0: float, size, free=("f", "k1")) -> dict:
    """The joint fit without each board in turn: {label: fit dict}."""
    return {b: fit({k: v for k, v in boards.items() if k != b}, f0, size, free) for b in boards}


def wall_err(spots, targets, cal: Calibration, loo: dict, options=None) -> dict:
    """Jackknife of the angle over the leave-one-board-out wall models: dict(err, shifts {board: deg}). spots: the
    reference photo's spot table; cal: the joint-fit calibration (its start is used for every refit)."""
    from .single import Options, measure_spots

    o = options or Options()
    base = measure_spots(spots, targets, cal, options=o).theta_deg
    th = {b: measure_spots(spots, targets, calibration(cal, fr), options=o, start=cal.start).theta_deg
          for b, fr in loo.items()}
    v = np.array(list(th.values()))
    n = len(v)
    err = float(np.sqrt((n - 1) / n * np.sum((v - v.mean()) ** 2))) if n > 1 else float("nan")
    return dict(err=err, shifts={b: float(x - base) for b, x in th.items()})
