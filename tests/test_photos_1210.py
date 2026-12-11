"""On the 12-10 photos (skipped unless SPECTROTATION_DATA points at pictures/upenn12-10)."""

import json
from pathlib import Path

import numpy as np
import pytest

from spectrotation import spots as sp
from spectrotation.geometry import Calibration
from spectrotation.io import load
from spectrotation.reference import Targets
from spectrotation.single import measure_spots

F = Path(__file__).parent / "fixtures"
pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def detected(request):
    import os

    d = os.environ.get("SPECTROTATION_DATA")
    if not d or not Path(d).is_dir():
        pytest.skip("photos not available (set SPECTROTATION_DATA)")
    cal = Calibration.from_json(F / "calibration_1210.json")
    TG = json.load(open(F / "targets_1210.json"))
    return cal, TG, {n: sp.detect(load(Path(d) / f"IMG_{n}.JPG", full_size=cal.size)) for n in TG["photos"]}


def test_detect_reproduces_spot_tables(detected):
    _, _, det = detected
    SP = json.load(open(F / "spots_1210.json"))
    for n, s in det.items():
        old = np.array([r[:2] for r in SP[n]["rows"]])
        assert len(s) == len(old), n
        assert np.allclose(np.c_[s.x, s.y], old, atol=0.01), n
        assert s.x0 == pytest.approx(SP[n]["x0"], abs=0.5)


def test_default_single_image(detected):
    """Core centroids for clipped spots: clipped spots fit as well as unclipped ones, and the photo scatter improves
    on the 12-10 analysis (0.0029 deg)."""
    cal, TG, det = detected
    th, r_clip, r_free = {}, [], []
    for n, s in det.items():
        r = measure_spots(s, Targets.from_pixels(*TG["photos"][n]["targets_px"]), cal)
        th[n] = r.theta_deg
        m = sp.index_orders(s.x, s.x0)
        clip = np.array([s.n_clip[m == k][0] > 0 for k in r.orders])
        res = np.hypot(*r.fit.resid_px.T)
        r_clip += list(res[clip])
        r_free += list(res[~clip])
    assert np.sqrt(np.mean(np.square(r_clip))) < 1.5 * np.sqrt(np.mean(np.square(r_free)))
    resid, k = [], 0
    for ns in TG["sets"].values():
        v = [th[n] for n in ns if n in TG["main_photos"]]
        if len(v) > 1:
            resid += list(np.array(v) - np.mean(v))
            k += 1
    assert np.sqrt(np.sum(np.square(resid)) / (len(resid) - k)) < 0.0025


def test_calibration_without_hand_crops():
    """Boards found with no hand-given positions; with the 12-10 choice of boards (the two door boards) the screen plane
    and reference fit reproduce the 12-10 calibration."""
    import os

    d = os.environ.get("SPECTROTATION_DATA")
    if not d or not Path(d).is_dir():
        pytest.skip("photos not available (set SPECTROTATION_DATA)")
    from spectrotation.calibrate import calibrate
    from spectrotation.geometry import Model

    old = Calibration.from_json(F / "calibration_1210.json")
    cal, rep = calibrate(
        [Path(d) / f"IMG_{n}.JPG" for n in ("7581", "7582", "7588", "7589")],
        Path(d) / "IMG_7586.JPG",
        f_px=8800.0,
        size=(6240, 4160),
        screen_offset_mm=60.0,
        screen_boards=["A", "B"],
    )
    assert sum(b["used"] for b in rep["boards"].values()) == 3  # the two door boards and the lower-right one
    assert np.degrees(np.arccos(np.clip(np.dot(cal.board_normal, old.board_normal), -1, 1))) < 0.01
    assert np.allclose(cal.board_point, old.board_point, atol=2.0)
    assert cal.start[4] == pytest.approx(old.start[4], abs=1e-4)  # psi (rad)
    D = Model(cal).describe(np.array(cal.start), rep["reference_fit"].anchor)
    assert D["grid_to_screen_m"] == pytest.approx(2.39, abs=0.02)


def test_registration_reproduces_1210():
    import os

    d = os.environ.get("SPECTROTATION_DATA")
    if not d or not Path(d).is_dir():
        pytest.skip("photos not available (set SPECTROTATION_DATA)")
    from spectrotation.register import register

    MU = json.load(open(F / "multi_1210.json"))
    names = list(MU["photos"])
    regs = register(
        [Path(d) / f"IMG_{n}.JPG" for n in names], Path(d) / f"IMG_{MU['reference']}.JPG", 8800.0, (6240, 4160)
    )
    for n in names:
        r = regs[f"IMG_{n}"]
        assert r.n_patches == MU["photos"][n]["n_patches"], n
        assert r.angles_deg[2] == pytest.approx(MU["photos"][n]["roll_deg"], abs=5e-4), n


def test_cli_single_photo(tmp_path):
    import os

    d = os.environ.get("SPECTROTATION_DATA")
    if not d or not Path(d).is_dir():
        pytest.skip("photos not available (set SPECTROTATION_DATA)")
    from spectrotation.__main__ import main

    ex = Path(__file__).parents[1] / "examples"
    main(
        [
            "measure",
            str(F / "calibration_1210.json"),
            str(Path(d) / "IMG_7588.JPG"),
            "--targets",
            str(ex / "targets_1210.json"),
            "-o",
            str(tmp_path),
        ]
    )
    r = json.load(open(tmp_path / "results.json"))
    assert r["theta_deg"] == pytest.approx(0.2052, abs=0.001)
    assert (tmp_path / "m1_single_photo_IMG_7588.png").exists() and (tmp_path / "m6_budget_absolute.png").exists()
