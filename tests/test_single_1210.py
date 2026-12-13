"""Single image on the 12-10 spot tables (no photos needed): order numbering and the angle vs the chord reproduce
the frozen challenge analysis (str07 order numbers, str09 per-photo angles)."""

import json

import numpy as np
import pytest

from spectrotation import spots as sp
from spectrotation.geometry import Calibration
from spectrotation.reference import Targets
from spectrotation.single import Options, measure_spots


@pytest.fixture(scope="module")
def data():
    from pathlib import Path

    F = Path(__file__).parent / "fixtures"
    cal = Calibration.from_json(F / "calibration_1210.json")
    SP = json.load(open(F / "spots_1210.json"))
    TG = json.load(open(F / "targets_1210.json"))
    spots = {
        n: sp.Spots.from_rows([[np.nan if v is None else v for v in r] for r in s["rows"]], s["x0"], s["y0"])
        for n, s in SP.items()
    }
    return cal, spots, TG


def test_order_numbers_match_1210(data):
    """Every order the 12-10 analysis numbered gets the same number, except the saturated +-1 (junk centroids)."""
    _, spots, TG = data
    for n, s in spots.items():
        m = sp.index_orders(s.x, s.x0)
        new = {round(x): int(k) for x, k in zip(s.x, m) if k != sp.NONE}
        for x, k in TG["photos"][n]["orders_12_10"]:
            if abs(k) >= 2:
                assert new.get(round(x)) == k, (n, x, k)


def test_order_numbers_survive_missing_orders(data):
    """Drop orders near the 0th and in the middle of a side: the rest keep their numbers."""
    _, spots, _ = data
    s = spots["7588"]
    m = sp.index_orders(s.x, s.x0)
    drop = np.isin(m, [-6, -4, -3, 2, 3, 4, 10, 11])
    m2 = sp.index_orders(s.x[~drop], s.x0)
    assert np.array_equal(m2, m[~drop])


LEGACY = Options(positions="fit", weights="distance", sigma=(0.3, 2.0))  # the 12-10 analysis settings


@pytest.fixture(scope="module")
def results(data):
    cal, spots, TG = data
    out = {}
    for n, s in spots.items():
        tg = Targets.from_pixels(*TG["photos"][n]["targets_px"])
        out[n] = measure_spots(s, tg, cal, options=LEGACY, photo=n)
    return out


def test_angles_match_1210(data, results):
    _, _, TG = data
    for n, r in results.items():
        assert r.theta_deg == pytest.approx(TG["photos"][n]["theta_deg"], abs=0.0015), n


def test_set_means_match_1210(data, results):
    _, _, TG = data
    for s, ns in TG["sets"].items():
        mean = np.mean([results[n].theta_deg for n in ns])
        assert mean == pytest.approx(TG["set_means"][s][0], abs=0.001), s


def test_photo_scatter(data, results):
    _, _, TG = data
    r, k = [], 0
    for ns in TG["sets"].values():
        v = [results[n].theta_deg for n in ns if n in TG["main_photos"]]
        if len(v) > 1:
            r += list(np.array(v) - np.mean(v))
            k += 1
    sig = np.sqrt(np.sum(np.square(r)) / (len(r) - k))
    assert sig == pytest.approx(TG["sigma_photo"], abs=0.001)


def test_result_contents(results):
    r = results["7588"]
    assert r.target_separation_m == pytest.approx(4.05, abs=0.01)
    assert r.describe["grid_to_screen_m"] == pytest.approx(2.40, abs=0.02)
    assert 0 < r.n_saturated < len(r.orders)
    assert r.rms_px < 5


def test_geometry_budget(data):
    from spectrotation.single import geometry_budget

    cal, spots, TG = data
    tg = Targets.from_pixels(*TG["photos"]["7588"]["targets_px"])
    r = measure_spots(spots["7588"], tg, cal)
    b = geometry_budget(spots["7588"], tg, cal, r)
    assert "Screen depth" not in b  # pixel targets: pure scale, no effect
    assert set(b) >= {"Grid tilt (horizontal)", "Screen-plane orientation", "Focal length", "Target depth", "Total"}
    assert 0.015 < b["Total"] < 0.04  # 12-10 analysis: 0.028
    assert b["Total"] == pytest.approx(np.sqrt(sum(v**2 for k, v in b.items() if k != "Total")))
    assert "Target position" not in b  # no pix_err given: unchanged
    # pix_err: each end moves pix_err / sqrt(2) across the chord -> about sqrt(2) pix_err / chord length (rad)
    tg5 = Targets.from_pixels(*TG["photos"]["7588"]["targets_px"], pix_err=5.0)
    b5 = geometry_budget(spots["7588"], tg5, cal, r)
    L = float(np.linalg.norm(np.diff(np.asarray(TG["photos"]["7588"]["targets_px"], float), axis=0)))
    assert b5["Target position"] == pytest.approx(np.degrees(np.sqrt(2) * 5.0 / L), rel=0.25)
    assert b5["Target depth"] == pytest.approx(b["Target depth"])


def test_quality_flags(data, results):
    from spectrotation.single import quality_flags

    assert results["7588"].flags == []
    f = results["7588"].fit
    assert any("saturated" in x for x in quality_flags(f, results["7588"].orders, 40))
    assert any("orders" in x for x in quality_flags(f, results["7588"].orders[:10], 0))
