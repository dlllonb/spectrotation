"""End to end on a synthetic site measurement with a known answer (synth.py): photos -> string vs wire normal ->
with the FARO points -> wires vs gravity and vs the SMRs. Checks values AND signs."""

import json

import numpy as np
import pytest

from spectrotation import burst, faro, synth


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    truth = synth.make_burst(out, n_photos=3, seed=3)
    paths = [out / p for p in truth["photos"]]
    res, _ = burst.measure_burst(paths, out / "marks.json", out / "camera.json", log=lambda *a: None)
    return out, truth, res


def test_string_vs_wire_normal(site):
    out, truth, res = site
    assert res["string_vs_wire_normal_deg"] == pytest.approx(truth["delta_deg"], abs=0.002)
    assert np.sign(res["string_vs_wire_normal_deg"]) == np.sign(truth["delta_deg"])
    assert res["geometry"]["psi_deg"] == pytest.approx(truth["psi_deg"], abs=0.03)


def test_wires_vs_gravity_and_smrs(site):
    out, truth, res = site
    pts = faro.read_points(out / "faro.csv")
    smr = [pts[f"grid{i}"].xyz for i in range(1, 5)]
    ends = [pts["string_low"].xyz, pts["string_high"].xyz]
    screen = [pts[f"screen{i}"].xyz for i in range(1, 5)] + ends
    w = faro.wires(ends, screen, smr, res["string_vs_wire_normal_deg"])
    assert w["theta_gravity_deg"] == pytest.approx(truth["wire_deg"], abs=0.002)
    assert w["theta_smr_deg"] == pytest.approx(truth["theta_smr_deg"], abs=0.002)
    # the convention in words: positive = the wires' right-hand end higher, looking along the beam
    assert (np.array(w["wire_direction"]) @ faro.UP > 0) == (truth["wire_deg"] > 0)


def test_wrong_sign_of_delta_is_detectable(site):
    """With delta of the other sign the answer is off by about 2 delta: the sign convention matters and is tested."""
    out, truth, res = site
    pts = faro.read_points(out / "faro.csv")
    smr = [pts[f"grid{i}"].xyz for i in range(1, 5)]
    ends = [pts["string_low"].xyz, pts["string_high"].xyz]
    w = faro.wires(ends, ends + [pts[f"screen{i}"].xyz for i in range(1, 5)], smr, -res["string_vs_wire_normal_deg"])
    assert abs(w["theta_gravity_deg"] - truth["wire_deg"]) > 1.5 * abs(truth["delta_deg"])


def test_encoder_map_recovers_harmonics():
    enc = np.arange(0, 360, 5.0)
    true = 0.03 * np.sin(np.radians(enc) + 0.4) + 0.01 * np.cos(2 * np.radians(enc))
    rng = np.random.default_rng(0)
    m = faro.encoder_map(enc, enc + true + rng.normal(0, 0.002, len(enc)))
    assert m["order"] == 2
    assert m["heldout_rms_deg"] == pytest.approx(0.002, rel=0.3)
    # one mistyped encoder value is flagged; both maps are reported
    f = enc + true + rng.normal(0, 0.002, len(enc))
    f[20] += 0.05
    c = faro.encoder_map_checked(enc, f)
    assert c["flagged"] == [20]
    assert c["map"]["heldout_rms_deg"] < 0.003 < c["map_all"]["heldout_rms_deg"]
    assert faro.encoder_map_checked(enc, enc + true)["flagged"] == []


def test_grid_rotations_from_smrs():
    rng = np.random.default_rng(1)
    base = np.array([[250, 0, 250], [-250, 0, 250], [-250, 0, -250], [250, 0, -250.0]])
    axis = np.array([0, 1.0, 0])
    sets, enc = {}, {}
    from scipy.spatial.transform import Rotation

    for i, a in enumerate(np.arange(0, 360, 30.0)):
        R = Rotation.from_rotvec(np.radians(a) * axis).as_matrix()
        sets[f"s{i}"] = base @ R.T + rng.normal(0, 0.005, base.shape)
        enc[f"s{i}"] = a
    r = faro.grid_rotations(sets, enc)
    assert np.allclose(r["angle_deg"], list(enc.values()), atol=0.003)


def test_marks_roundtrip(tmp_path):
    m = burst.Marks(zero_order=[1, 2], row_point=[3, 4], string=[[5, 6], [7, 8]], rectangles=[])
    m.save(tmp_path / "m.json")
    assert burst.Marks.load(tmp_path / "m.json").string == [[5, 6], [7, 8]]
    assert json.load(open(tmp_path / "m.json"))["zero_order"] == [1, 2]


def test_quick_check_on_synthetic(tmp_path):
    from spectrotation import synth

    synth.make_burst(tmp_path, n_photos=1)
    res = burst.quick_check(
        next(tmp_path.glob("SYN_*.png")),
        tmp_path / "marks.json",
        str(tmp_path / "camera.json"),
        overlay=tmp_path / "check.png",
    )
    assert not any(lvl == "bad" for lvl, _ in res), res
    assert any(m.startswith("string") and lvl == "ok" for lvl, m in res)
    assert (tmp_path / "check.png").exists()


def test_combine_scales_up_when_hangs_scatter(tmp_path):
    from spectrotation.site_cli import combine

    files = []
    for i, v in enumerate([0.300, 0.301, 0.299, 0.330]):  # the last hang is far off its error
        w = dict(
            wires=dict(theta_gravity_deg=v, errors_deg=dict(theta_gravity_deg=dict(photos=0.002, faro_points=0.0005))),
            theta_gravity_budget=dict(terms={"string sag (estimate)": 0.0015}),
        )
        f = tmp_path / f"h{i}.json"
        f.write_text(json.dumps(w))
        files.append(f)
    c = combine(files[:3])
    assert c["scale"] == 1.0 and c["mean_deg"] == pytest.approx(0.300, abs=1e-6)
    c = combine(files)
    assert c["scale"] > 3 and c["error_deg"] > 0.005  # never averaged down: the scatter sets the error


def test_row_only_burst(tmp_path):
    from spectrotation import synth

    truth = synth.make_burst(tmp_path, n_photos=3)
    m = burst.Marks.load(tmp_path / "marks.json")
    m.string = []
    res, _ = burst.measure_burst(
        sorted(tmp_path.glob("SYN_*.png")), m, str(tmp_path / "camera.json"), log=lambda *a: None
    )
    assert "string_vs_wire_normal_deg" not in res
    assert res["psi_deg"] == pytest.approx(truth["psi_deg"], abs=0.01)
    assert res["error_deg"] < 0.002


def test_lens_from_straight_lines():
    from spectrotation.camera import Camera
    from spectrotation.lens import fit_lens

    rng = np.random.default_rng(0)
    size, true = (2400, 3600), Camera(f_px=4000, k1=0.04)
    lines = []
    for a, b in [((-0.25, -0.4), (-0.2, 0.4)), ((0.25, -0.4), (0.27, 0.4)), ((-0.25, 0.38), (0.25, 0.4))]:
        x = np.array(a) + np.linspace(0, 1, 200)[:, None] * (np.array(b) - np.array(a))
        lines.append(true.distort(x, size) + rng.normal(0, 0.15, (200, 2)))
    r = fit_lens(lines, size, 4000)
    assert abs(r["k1"] - 0.04) < 4 * r["k1_err_abs"] < 0.002
    assert r["rms_after_px"] < 0.2 < r["rms_before_px"]
