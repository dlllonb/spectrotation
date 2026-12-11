import numpy as np
import pytest

from spectrotation.geometry import Calibration, Model, variants
from spectrotation.reference import Targets


@pytest.fixture
def cal(fixtures):
    return Calibration.from_json(fixtures / "calibration_1210.json")


def test_calibration_roundtrip(cal, tmp_path):
    cal.to_json(tmp_path / "c.json")
    assert Calibration.from_json(tmp_path / "c.json") == cal


def test_pixel_screen_roundtrip(cal):
    M = Model(cal, k1=0.01)
    px = np.array([[500.0, 2200.0], [3100.0, 2260.0], [5900.0, 2300.0]])
    P = M.pixel_to_screen(px)
    assert np.allclose(P @ M.n, M.d)
    assert np.allclose(M.project(P), px, atol=1e-6)
    u, v = M.screen_uv(px)
    assert np.allclose(M.uv_to_point(u, v), P)


def test_angle_follows_psi(cal):
    """Rotating the grid by delta about its normal changes the angle vs any fixed direction by +delta."""
    M = Model(cal)
    p = np.array(cal.start)
    anchor = np.array([2731.0, 2265.0])
    tg = Targets.from_pixels([600.0, 2200.0], [5800.0, 2290.0])
    a0 = M.angle_vs_direction(p, anchor, tg.direction(M))
    q = p.copy()
    q[4] += np.radians(0.1)
    assert M.angle_vs_direction(q, anchor, tg.direction(M)) - a0 == pytest.approx(0.1, abs=1e-9)


def test_targets_depth(cal):
    M = Model(cal)
    tg0 = Targets.from_pixels([600.0, 2200.0], [5800.0, 2290.0])
    tg1 = Targets.from_pixels([600.0, 2200.0], [5800.0, 2290.0], depth_mm=30.0)
    assert np.allclose(tg1.points(M) @ M.n, M.d - 30.0)
    assert tg0.separation_m(M) == pytest.approx(4.0, abs=0.3)


def test_variants_cover_the_budget(cal):
    assert set(variants(cal)) == {
        "Screen depth",
        "Focal length",
        "Beam pitch",
        "Lens distortion",
        "Grid tilt (horizontal)",
        "Screen-plane orientation",
    }
