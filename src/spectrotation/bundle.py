"""Wall model from several cameras at once (v0.2, from challenge_1214 s81).

All cameras see the same flat boards on the wall. One fit: per camera focal length, k1 and pose; one board layout on
the wall shared by all cameras (each board rigid, free in the wall plane; the first board defines the frame). The
board scale only scales the scene (angles do not depend on it). leave_one_out() refits without each board in turn:
its spread (jackknife) is the honest wall-model error, larger than the fit covariance when sheets are warped.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .jointwall import _project, _rodrigues, _single_pose


def fit(boards, f0, size, free_scale=False, max_rms=3.0):
    """boards: {cam: {label: (px (N, 2), obj (N, 2) mm)}}, the same labels in every camera.
    f0: {cam: starting focal length (px)}; size: image (w, h), principal point at the centre.
    max_rms: largest acceptable rms corner residual (px, over all cameras and boards); None: no check. Flat boards
    fit to ~0.1-0.7 px; several px means mislabelled boards, a wrong corner order or a failed fit.
    Raises RuntimeError if the optimizer reports failure (e.g. evaluation limit reached) and ValueError if the rms
    exceeds max_rms.
    Returns dict(rms, per_board, poses, cams={cam: f, f_err, k1, k1_err, normal, point (camera frame, mm)})."""
    import cv2

    cams_ = list(boards)
    labels = list(boards[cams_[0]])
    c0 = np.array(size, float) / 2

    def unpack(x):
        i, cams = 0, {}
        for c in cams_:
            cams[c] = (f0[c] * (1 + x[i]), x[i + 1], _rodrigues(x[i + 2:i + 5]), x[i + 5:i + 8] * 1000)
            i += 8
        poses = {labels[0]: (0.0, 0.0, 0.0, 1.0)}
        for b in labels[1:]:
            th, u, v = x[i], x[i + 1] * 100, x[i + 2] * 100
            i += 3
            sc = 1.0
            if free_scale:
                sc = 1 + x[i]
                i += 1
            poses[b] = (th, u, v, sc)
        return cams, poses

    def wall(c, b, pose):
        th, u, v, sc = pose
        Rz = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        w = sc * np.asarray(boards[c][b][1], float)[:, :2] @ Rz.T + [u, v]
        return np.c_[w, np.zeros(len(w))]

    def resid(x):
        cams, poses = unpack(x)
        return np.concatenate([(_project(wall(c, b, poses[b]) @ cams[c][2].T + cams[c][3], cams[c][0], cams[c][1], c0)
                                - boards[c][b][0]).ravel() for c in cams_ for b in labels])

    obj3 = lambda c, b: np.c_[np.asarray(boards[c][b][1], float)[:, :2], np.zeros(len(boards[c][b][1]))]
    init = {c: {b: _single_pose(np.asarray(boards[c][b][0], float), obj3(c, b), f0[c], size) for b in labels}
            for c in cams_}
    x0 = []
    for c in cams_:
        R0, t0 = init[c][labels[0]]
        x0 += [0.0, 0.0] + list(cv2.Rodrigues(R0)[0].ravel()) + list(t0 / 1000)
    # layout start from the camera that sees the boards most square-on
    ref = min(cams_, key=lambda c: abs(np.degrees(np.arccos(abs(init[c][labels[0]][0][2, 2])))))
    R0, t0 = init[ref][labels[0]]
    for b in labels[1:]:
        Rb, tb = init[ref][b]
        ax, pos = R0.T @ Rb[:, 0], R0.T @ (tb - t0)
        x0 += [np.arctan2(ax[1], ax[0]), pos[0] / 100, pos[1] / 100] + ([0.0] if free_scale else [])
    r = least_squares(resid, np.array(x0), method="lm", x_scale="jac", max_nfev=40000)
    if not r.success:
        raise RuntimeError(f"bundle fit did not converge: {r.message}")
    cams, poses = unpack(r.x)
    res = r.fun.reshape(-1, 2)
    dof = max(len(r.fun) - len(r.x), 1)
    sig = np.sqrt(np.diag(np.linalg.pinv(r.jac.T @ r.jac) * float(r.fun @ r.fun / dof)))
    per, k = {}, 0
    for c in cams_:
        for b in labels:
            n = len(boards[c][b][0])
            per[f"{c} {b}"] = float(np.sqrt(np.mean(np.sum(res[k:k + n] ** 2, 1))))
            k += n
    out = dict(rms=float(np.sqrt(np.mean(np.sum(res**2, 1)))), per_board=per, poses=poses, cams={})
    if max_rms is not None and out["rms"] > max_rms:
        worst = max(per, key=per.get)
        raise ValueError(f"bundle rms {out['rms']:.2f} px > max_rms {max_rms} px (worst board {worst}: "
                         f"{per[worst]:.2f} px): mislabelled boards or wrong corner order?")
    for j, c in enumerate(cams_):
        f, k1, R, t = cams[c]
        nrm = R[:, 2] * (1 if R[:, 2] @ t > 0 else -1)
        out["cams"][c] = dict(f=float(f), f_err=float(sig[8 * j] * f0[c]), k1=float(k1), k1_err=float(sig[8 * j + 1]),
                              normal=nrm, point=t)
    return out


def leave_one_out(boards, f0, size, max_rms=3.0):
    """{label: fit without that board}; needs >= 4 boards (each refit keeps >= 3, and the jackknife needs several
    values to mean anything)."""
    labels = list(next(iter(boards.values())))
    if len(labels) < 4:
        raise ValueError(f"leave_one_out needs >= 4 boards, got {len(labels)}")
    return {b: fit({c: {l: v for l, v in d.items() if l != b} for c, d in boards.items()}, f0, size, max_rms=max_rms)
            for b in labels}


def jackknife(values):
    """Jackknife standard error of leave-one-out values."""
    v = np.asarray(values, float)
    return float(np.sqrt((len(v) - 1) / len(v) * np.sum((v - v.mean()) ** 2)))
