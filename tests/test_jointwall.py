"""The joint wall fit (v0.1.5) recovers a known camera and wall from boards at unknown places on the wall."""
import numpy as np

from spectrotation import jointwall
from spectrotation.geometry import Calibration


def _scene(f=3000.0, k1=0.01, yaw=25.0, size=(6000, 4000), noise=0.1, seed=1):
    rng = np.random.default_rng(seed)
    a = np.radians(yaw)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    t = np.array([0.0, 0.0, 3000.0])
    grid = np.array([[i * 25.0, j * 25.0] for j in range(6) for i in range(8)])
    boards = {}
    for k, (u, v, th) in enumerate([(-1200, -300, 0.05), (0, -350, -0.03), (1100, -250, 0.02),
                                    (-1100, 300, -0.04), (50, 350, 0.01), (1200, 320, 0.03)]):
        Rz = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        w = grid @ Rz.T + [u, v]
        P = np.c_[w, np.zeros(len(w))] @ R.T + t
        px = jointwall._project(P, f, k1, np.array(size) / 2) + rng.normal(0, noise, (len(w), 2))
        boards[chr(65 + k)] = (px, grid)
    n = R[:, 2]
    return boards, f, k1, n, size


def test_joint_fit_recovers_camera_and_wall():
    boards, f, k1, n, size = _scene()
    fr = jointwall.fit(boards, 2900.0, size)
    assert abs(fr["f"] / f - 1) < 0.003
    assert abs(fr["k1"] - k1) < 0.003
    assert np.degrees(np.arccos(abs(fr["normal"] @ n))) < 0.05
    assert fr["rms_px"] < 0.2
    loo = jointwall.leave_one_out(boards, 2900.0, size)
    assert set(loo) == set(boards)
    cal = jointwall.calibration(Calibration(f_px=2900.0, size=size, board_point=[0, 0, 1], board_normal=[0, 0, 1]),
                                fr)
    assert cal.f_px == fr["f"] and cal.alt_normals == {}
