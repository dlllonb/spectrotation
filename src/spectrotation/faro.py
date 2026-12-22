"""FARO tracker points: the string, the screen and the grid SMRs; wires vs gravity and vs the SMRs; the grid's rotation
per encoder setting and the encoder map.

Frame: the FARO frame in mm with z UP (levelled tracker; verify the level by a reversal at the site).

Wire direction. The photos give delta, the string's angle to the wire normal on the screen (burst.py; counterclockwise
as seen from the camera, which looks at the screen from the grid's side). The wire normal on the screen is the string
direction turned back by delta about the screen normal; the wires are perpendicular to it and lie in the grid plane:
    u_wn = rot(n_screen, -delta) u_string,    w = u_wn x n_grid.
Angles are reported as seen looking along the beam (from the grid toward the screen), counterclockwise positive:
  - theta_gravity: the wires' angle above horizontal (the right-hand end higher is positive);
  - theta_smr: the wires' angle from the line SMR a - SMR b, both projected into the grid plane, as a line: in
    (-90, 90] deg, whatever the order of the two SMRs and however the pair is oriented.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

UP = np.array([0.0, 0.0, 1.0])


@dataclass
class Point:
    xyz: np.ndarray  # mean of the shots (mm)
    sd: np.ndarray  # shot scatter per axis (mm; 0 for a single shot)
    n: int


def read_points(path) -> dict[str, Point]:
    """FARO points by name. Two formats:
    - the CAM2 text export (tab separated, columns 'Feature', 'x', 'y', 'z'; one row per shot; numbers may have ',');
    - a CSV 'name,x,y,z' (repeated names are shots of one point).
    """
    rows = []
    with open(path, newline="") as fh:
        text = fh.read()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if "\t" in lines[0]:
        head = [h.strip().lower() for h in lines[0].split("\t")]
        iF, ix, iy, iz = head.index("feature"), head.index("x"), head.index("y"), head.index("z")
        for ln in lines[1:]:
            p = ln.split("\t")
            if len(p) <= iz or p[iF].strip().lower() == "feature":
                continue
            try:
                xyz = [float(p[i].strip().replace(",", "")) for i in (ix, iy, iz)]
            except ValueError:
                continue
            rows.append((p[iF].strip(), xyz))
    else:
        for r in csv.reader(lines):
            if not r or r[0].startswith("#") or r[0].strip().lower() == "name":
                continue
            rows.append((r[0].strip(), [float(v) for v in r[1:4]]))
    by = {}
    for name, xyz in rows:
        by.setdefault(name, []).append(xyz)
    return {k: Point(np.mean(v, 0), np.std(v, 0, ddof=1) if len(v) > 1 else np.zeros(3), len(v)) for k, v in by.items()}


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def plane_normal(P) -> np.ndarray:
    P = np.asarray(P, float)
    return np.linalg.svd(P - P.mean(0))[2][2]


def string_vs_vertical(p_low, p_high) -> dict:
    """The string's tilt from vertical (deg) and the direction it leans to (azimuth in the FARO xy plane, deg)."""
    u = _unit(np.asarray(p_high) - np.asarray(p_low))
    return dict(
        tilt_deg=float(np.degrees(np.arccos(np.clip(abs(u @ UP), -1, 1)))),
        lean_azimuth_deg=float(np.degrees(np.arctan2(u[1], u[0]))),
        length_mm=float(np.linalg.norm(np.asarray(p_high) - np.asarray(p_low))),
    )


def _rotate(v, axis, ang_deg):
    return Rotation.from_rotvec(np.radians(ang_deg) * _unit(axis)).apply(v)


def _signed(a, b, axis):
    """Angle from a to b about `axis` (right hand), deg."""
    return float(np.degrees(np.arctan2(np.cross(a, b) @ axis, a @ b)))


def wires(string_ends, screen_pts, smr_pts, delta_deg, smr_pair=(0, 1)) -> dict:
    """Wire direction and its angles. string_ends: two points (mm); screen_pts: >= 3 points on the screen (the string
    ends may be among them); smr_pts: >= 3 grid SMR centres; delta_deg: string vs wire normal from the photos."""
    S = np.asarray(smr_pts, float)
    E = np.asarray(string_ends, float)
    P = np.asarray(screen_pts, float)
    g0 = S.mean(0)
    n_grid = _unit(plane_normal(S))
    beam = n_grid if n_grid @ (P.mean(0) - g0) > 0 else -n_grid  # looking along the beam: grid -> screen
    n_scr = _unit(plane_normal(P))
    n_scr = n_scr if n_scr @ (g0 - P.mean(0)) > 0 else -n_scr  # toward the grid and the camera
    u_s = _unit(E[1] - E[0])
    u_s = u_s - (u_s @ n_scr) * n_scr  # in the screen plane
    u_wn = _unit(_rotate(u_s, n_scr, -delta_deg))  # camera's counterclockwise = about the normal toward it
    w = _unit(np.cross(u_wn, n_grid))
    right = _unit(np.cross(beam, UP))  # horizontal in the grid plane, to the right when looking along the beam
    if w @ right < 0:
        w = -w
    view = -beam  # counterclockwise as seen looking along the beam = about the axis toward the viewer
    a, b = smr_pair
    ref = S[b] - S[a]
    ref = _unit(ref - (ref @ n_grid) * n_grid)
    if ref @ w < 0:  # a line: taken along the wires' sense, so the angle between the two lines is within 90 deg
        ref = -ref
    return dict(
        theta_gravity_deg=_signed(right, w, view),
        theta_smr_deg=_signed(ref, w, view),
        smr_pair=list(smr_pair),
        wire_direction=w.tolist(),
        wire_normal_on_screen=u_wn.tolist(),
        grid_normal_vs_horizontal_deg=float(np.degrees(np.arcsin(abs(n_grid @ UP)))),
        screen_normal_vs_horizontal_deg=float(np.degrees(np.arcsin(abs(n_scr @ UP)))),
    )


def wires_with_errors(
    string_ends,
    screen_pts,
    smr_pts,
    delta_deg,
    delta_err_deg,
    point_err_mm=0.02,
    n_mc=2000,
    smr_pair=(0, 1),
    seed=0,
    point_errs=None,
) -> dict:
    """wires() plus Monte Carlo errors: FARO point scatter (point_err_mm per axis, or per point: point_errs =
    (string ends, screen points, SMRs), each an array of mm) and the photo error, separately.
    The FARO part is also split into the string-and-screen points and the SMR points (combine needs to know which
    part is shared when several hangs use the same SMR points). screen_pts may repeat the string ends: they are then
    moved together with the ends (one measurement, one draw)."""
    base = wires(string_ends, screen_pts, smr_pts, delta_deg, smr_pair)
    rng = np.random.default_rng(seed)
    keys = ("theta_gravity_deg", "theta_smr_deg")

    def spread(fn):  # about the base value, modulo 180 deg (angles between lines)
        v = np.array([[fn()[k] for k in keys] for _ in range(n_mc)])
        d = (v - np.array([base[k] for k in keys]) + 90.0) % 180.0 - 90.0
        return dict(zip(keys, d.std(0).tolist()))

    E, P, S = (np.asarray(x, float) for x in (string_ends, screen_pts, smr_pts))
    same = [
        int(np.argmin(np.linalg.norm(E - p, axis=1))) if np.linalg.norm(E - p, axis=1).min() < 1e-9 else -1 for p in P
    ]

    eE, eP, eS = (
        (np.full(len(X), float(point_err_mm)) for X in (E, P, S))
        if point_errs is None
        else (np.asarray(x, float) for x in point_errs)
    )

    def drawn(on_es, on_smr):
        dE = rng.normal(0, 1, E.shape) * eE[:, None] * on_es
        dP = np.array([dE[j] if j >= 0 else rng.normal(0, 1, 3) * eP[i] * on_es for i, j in enumerate(same)])
        return E + dE, P + dP, S + rng.normal(0, 1, S.shape) * eS[:, None] * on_smr

    faro = spread(lambda: wires(*drawn(1, 1), delta_deg, smr_pair))
    ends_screen = spread(lambda: wires(*drawn(1, 0), delta_deg, smr_pair))
    smrs = spread(lambda: wires(*drawn(0, 1), delta_deg, smr_pair))
    photo = spread(lambda: wires(E, P, S, delta_deg + rng.normal(0, delta_err_deg), smr_pair))
    base["errors_deg"] = {
        k: dict(faro_points=faro[k], faro_string_screen=ends_screen[k], faro_smr=smrs[k], photos=photo[k]) for k in keys
    }
    return base


# ---------------------------------------------------------------- the grid's rotation per setting (4 SMRs)
def _kabsch(P, Q):
    Pm, Qm = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - Pm).T @ (Q - Qm))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, Qm - R @ Pm


def _twist(R, a):
    q = Rotation.from_matrix(R).as_quat()
    return np.degrees(2 * np.arctan2(q[:3] @ a, q[3]))


def grid_rotations(sets: dict, encoder: dict | None = None) -> dict:
    """sets: setting -> (k, 3) SMR centres (same SMR order in every setting). Returns the angle of each setting about
    the common rotation axis (deg, relative to the first setting; swing-twist, no Euler order), the axis, and the
    off-axis swing (the grid's wobble) per setting. With encoder readings the angles are unwrapped to follow them."""
    names = list(sets)
    M = {k: np.asarray(sets[k], float) for k in names}
    shape = M[names[0]] - M[names[0]].mean(0)
    for _ in range(5):  # mean shape (Procrustes)
        al = []
        for k in names:
            R, t = _kabsch(M[k], shape)
            al.append(M[k] @ R.T + t)
        shape = np.mean(al, 0)
        shape -= shape.mean(0)
    rot, fit_um = {}, {}
    for k in names:
        R, t = _kabsch(shape, M[k])
        rot[k] = R
        fit_um[k] = float(np.sqrt(np.mean(np.sum((M[k] - (shape @ R.T + t)) ** 2, 1))) * 1e3)
    rv = []
    for k in names:
        v = Rotation.from_matrix(rot[k] @ rot[names[0]].T).as_rotvec()
        if 0.3 < np.linalg.norm(v) < np.pi - 0.3:
            rv.append(v / np.linalg.norm(v))
    if rv:
        ref = rv[0]
        axis = _unit(np.mean([v * np.sign(v @ ref) for v in rv], 0))
    else:  # all settings within ~17 deg: the axis from the grid plane normal
        axis = _unit(plane_normal(shape))
    ang = np.array([_twist(rot[k] @ rot[names[0]].T, axis) for k in names])
    swing = []
    for k in names:
        Rr = rot[k] @ rot[names[0]].T
        tw = Rotation.from_rotvec(np.radians(_twist(Rr, axis)) * axis)
        swing.append(float(np.degrees(np.linalg.norm((Rotation.from_matrix(Rr) * tw.inv()).as_rotvec()))))
    if encoder is not None:
        enc = np.array([encoder[k] for k in names], float)
        best = None
        for sg in (1, -1):
            a = sg * ang
            r = (a - (enc - enc[0]) + 180.0) % 360.0 - 180.0
            if best is None or np.std(r) < best[0]:
                best = (np.std(r), (enc - enc[0]) + r)
        ang = best[1]
    return dict(
        settings=names,
        angle_deg=ang.tolist(),
        axis=axis.tolist(),
        swing_deg=swing,
        fit_rms_um=fit_um,
        axis_vs_vertical_deg=float(np.degrees(np.arccos(abs(axis @ UP)))),
    )


def settings_from_points(points: dict[str, Point], pattern=r"^(?P<setting>.+?)_grid(?P<smr>\d+)$") -> dict:
    """Group FARO points named '<setting>_grid<k>' (the 12-17 convention, e.g. 'test12_grid3') into settings."""
    out = {}
    for name, p in points.items():
        m = re.match(pattern, name)
        if m:
            out.setdefault(m.group("setting"), {})[int(m.group("smr"))] = p.xyz
    full = {k: v for k, v in out.items() if len(v) == max(len(x) for x in out.values())}
    return {k: np.array([v[i] for i in sorted(v)]) for k, v in full.items()}


# ---------------------------------------------------------------- the encoder map
def _design(x, N):
    xr = np.radians(x)
    cols = [np.ones_like(xr)]
    for k in range(1, N + 1):
        cols += [np.cos(k * xr), np.sin(k * xr)]
    return np.array(cols).T


def encoder_map(encoder_deg, faro_deg, max_order=10) -> dict:
    """FARO angle minus encoder as a periodic function of the encoder reading. The Fourier order is the simplest
    whose leave-one-out (held-out) rms is within 5 % of the best; that held-out rms is the per-setting error of the
    encoder after the map."""
    x = np.asarray(encoder_deg, float)
    y = np.asarray(faro_deg, float) - x
    y = y - y.mean()
    tab = []
    for N in range(0, max_order + 1):
        if 2 * N + 1 > len(x) - 5:
            break
        A = _design(x, N)
        H = A @ np.linalg.pinv(A)
        r = y - H @ y
        tab.append((N, float(np.sqrt(np.mean((r / (1 - np.diag(H))) ** 2)))))
    best = min(v for _, v in tab)
    N = min(n for n, v in tab if v <= 1.05 * best)
    A = _design(x, N)
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    xx = np.linspace(0, 360, 721)
    return dict(
        order=N,
        heldout_rms_deg=dict(tab)[N],
        loo_table=tab,
        coef=c.tolist(),
        residual_deg=(y - A @ c).tolist(),
        curve_x=xx.tolist(),
        curve_deg=(_design(xx, N) @ c).tolist(),
        peak_to_peak_deg=float(np.ptp(_design(xx, N) @ c)),
    )


def apply_map(m: dict, encoder_deg) -> np.ndarray:
    """Encoder reading -> corrected angle (deg), up to the constant offset."""
    x = np.asarray(encoder_deg, float)
    return x + _design(np.atleast_1d(x), m["order"]) @ np.asarray(m["coef"])


def encoder_map_checked(encoder_deg, faro_deg, max_order=10, flag_at=5.0) -> dict:
    """The encoder map with every setting, and again without the settings whose held-out residual is beyond
    `flag_at` x the robust held-out rms (a typo in a written encoder value, a bumped stage). Both are returned and
    reported (no silent exclusion); 'map' is the one without the flagged settings, 'map_all' keeps them all."""
    x = np.asarray(encoder_deg, float)
    f = np.asarray(faro_deg, float)
    m_all = encoder_map(x, f, max_order)
    A = _design(x, m_all["order"])
    H = A @ np.linalg.pinv(A)
    r = np.asarray(m_all["residual_deg"]) / (1 - np.diag(H))  # held-out residuals
    robust = max(1.4826 * np.median(np.abs(r - np.median(r))), 1e-4)  # floor: 0.1 mdeg, below any real map
    bad = np.abs(r - np.median(r)) > flag_at * robust
    m = encoder_map(x[~bad], f[~bad], max_order) if bad.any() else m_all
    return dict(
        map=m,
        map_all=m_all,
        flagged=np.flatnonzero(bad).tolist(),
        flagged_heldout_deg=r[bad].tolist(),
        robust_heldout_rms_deg=float(robust),
    )
