"""End to end on a synthetic site measurement with a known answer (synth.py): photos -> string vs wire normal ->
with the FARO points -> wires vs gravity and vs the SMRs. Checks values AND signs."""

import json
from pathlib import Path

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
    assert abs(res["geometry"]["psi_deg"]) == pytest.approx(truth["psi_deg"], abs=0.03)  # its sign follows the image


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


def test_combine_two_cameras_share_the_faro_error(tmp_path):
    """Two cameras on one hang share the FARO string: one FARO error, and the cameras are tested on photo errors."""
    from spectrotation.site_cli import combine

    def put(name, v, ends):
        w = dict(
            wires=dict(theta_gravity_deg=v, errors_deg=dict(theta_gravity_deg=dict(photos=0.001, faro_points=0.002))),
            theta_gravity_budget=dict(terms={}),
            string_ends_mm=ends,
        )
        f = tmp_path / name
        f.write_text(json.dumps(w))
        return f

    a = [[0, 0, 0], [4000, 0, 10]]
    b = [[0, 5, 0], [4000, 5, 12]]
    c = combine([put("a1.json", 0.300, a), put("a2.json", 0.301, a), put("b1.json", 0.302, b)])
    assert [h["cameras"] for h in c["hangs"]] == [2, 1]
    # hang a: photos 0.001/sqrt 2, FARO 0.002 once (not 0.002/sqrt 2)
    ea = np.hypot(0.001 / np.sqrt(2), 0.002)
    eb = np.hypot(0.001, 0.002)
    assert c["stat_deg"] == pytest.approx(1 / np.sqrt(1 / ea**2 + 1 / eb**2), rel=1e-9)
    assert c["camera_ndf"] == 1 and c["camera_chi2"] == pytest.approx(0.0005**2 * 2 / 0.001**2, rel=1e-6)
    far = combine([put("a1.json", 0.300, a), put("a2.json", 0.310, a)])  # the cameras disagree by 7 sigma
    assert far["scale"] > 5


def _wires_file(path, v, ends, side=1, smr=None, camera="cam A", glare=(100.0, 200.0), parts=None, ss=0.001, smr_e=0.0):
    parts = parts or dict(burst=0.001, speckle=0.0, perspective=0.0, lens=0.0, row=0.0)
    ph = float(np.sqrt(sum(x**2 for x in parts.values())))
    e = dict(
        photos=ph, faro_points=float(np.hypot(ss, smr_e)), faro_string_screen=ss, faro_smr=smr_e, photos_parts=parts
    )
    w = dict(
        wires=dict(theta_gravity_deg=v, errors_deg=dict(theta_gravity_deg=e)),
        theta_gravity_budget=dict(terms={}),
        string_ends_mm=ends,
        smr_mm=smr or [[0, 0, 0], [500, 0, 0], [500, 0, 500]],
        string_side=side,
        camera_id=camera,
        glare_px=list(glare),
    )
    path.write_text(json.dumps(w))
    return path


def test_combine_keeps_shared_errors(tmp_path):
    """Errors shared between bursts are not averaged down: speckle at one camera pose, lens per camera, the row
    terms always, the SMR points when the same, the perspective per camera with the sign of the string's side."""
    from spectrotation.site_cli import combine

    parts = dict(burst=0.001, speckle=0.0015, perspective=0.002, lens=0.0005, row=0.0003)
    hangs = [[[0, k, 0], [4000, k, 10]] for k in range(10)]
    # 4 hangs, the camera never moved, the string always on one side: only the burst and FARO-string parts average
    c = combine([_wires_file(tmp_path / f"a{k}.json", 0.3, hangs[k], parts=parts, smr_e=0.003) for k in range(4)])
    t = c["terms"]
    assert t["speckle (per camera pose)"] == pytest.approx(0.0015)
    assert t["perspective (per camera)"] == pytest.approx(0.002)
    assert t["lens (per camera)"] == pytest.approx(0.0005)
    assert t["row model and row screen"] == pytest.approx(0.0003)
    assert t["FARO SMR points"] == pytest.approx(0.003)
    assert t["photos, each burst"] == pytest.approx(0.0005)
    assert t["FARO string and screen points"] == pytest.approx(0.0005)
    # the camera moved between hangs (speckle averages), the string on alternate sides (the perspective cancels)
    c = combine(
        [
            _wires_file(tmp_path / f"b{k}.json", 0.3, hangs[k], side=(-1) ** k, glare=(100 + 50 * k, 200), parts=parts)
            for k in range(4)
        ]
    )
    assert c["terms"]["speckle (per camera pose)"] == pytest.approx(0.00075)
    assert "perspective (per camera)" not in c["terms"]
    # 9 hangs on one side, 1 on the other: equal weights would leave 8/10 of the perspective; the weights (>= 0) may
    # lean on the lone hang to balance the sides, but only where that lowers the total error
    c = combine(
        [
            _wires_file(
                tmp_path / f"c{k}.json", 0.3, hangs[k], side=1 if k else -1, glare=(100 + 50 * k, 200), parts=parts
            )
            for k in range(10)
        ]
    )
    assert c["terms"]["perspective (per camera)"] < 0.0016
    equal = np.sqrt((0.001**2 + 0.0015**2 + 0.001**2) / 10 + 0.0016**2 + 0.0005**2 + 0.0003**2)
    assert c["stat_deg"] < equal


def test_combine_two_cameras_and_repeated_bursts(tmp_path):
    """Two cameras on one hang: their lens and perspective differ, so those average; the FARO string is shared.
    Two bursts from one camera pose: they share everything but the burst part."""
    from spectrotation.site_cli import combine

    parts = dict(burst=0.0005, speckle=0.0, perspective=0.001, lens=0.003, row=0.0)
    ends = [[0, 0, 0], [4000, 0, 10]]
    two = combine(
        [
            _wires_file(tmp_path / "a.json", 0.300, ends, camera="cam A", parts=parts),
            _wires_file(tmp_path / "b.json", 0.300, ends, camera="cam B", glare=(900, 50), parts=parts),
        ]
    )
    assert two["terms"]["lens (per camera)"] == pytest.approx(0.003 / np.sqrt(2))
    assert two["terms"]["FARO string and screen points"] == pytest.approx(0.001)
    assert two["camera_ndf"] == 1 and two["scale"] == 1.0
    # the cameras 1.5 sigma apart on their full errors (lens included): not a failed test
    sd = np.sqrt(2) * np.sqrt(sum(x**2 for x in parts.values()))
    off = combine(
        [
            _wires_file(tmp_path / "c.json", 0.300, ends, camera="cam A", parts=parts),
            _wires_file(tmp_path / "d.json", 0.300 + 1.5 * sd, ends, camera="cam B", glare=(900, 50), parts=parts),
        ]
    )
    assert off["camera_chi2"] == pytest.approx(2.25, rel=1e-6)
    same = combine(
        [
            _wires_file(tmp_path / "e.json", 0.300, ends, parts=parts),
            _wires_file(tmp_path / "f.json", 0.3002, ends, parts=parts),
        ]
    )
    assert same["terms"]["perspective (per camera)"] == pytest.approx(0.001)
    assert same["terms"]["lens (per camera)"] == pytest.approx(0.003)
    assert same["terms"]["photos, each burst"] == pytest.approx(0.0005 / np.sqrt(2))
    # shared errors of slightly different size must not be 'cancelled' by weights of opposite sign
    p2 = dict(parts, perspective=0.00105)
    near = combine(
        [
            _wires_file(tmp_path / "g.json", 0.300, ends, parts=parts),
            _wires_file(tmp_path / "h.json", 0.301, ends, parts=p2),
        ]
    )
    assert all(0 < w < 1 for w in near["weights"].values())
    assert 0.001 <= near["terms"]["perspective (per camera)"] <= 0.00105


def test_combine_pose_groups_and_refusals(tmp_path):
    """A camera creeping 3 px per hang is one pose throughout (the covariance stays valid, chi2 >= 0); the same burst
    given twice, or files with different estimates, are refused."""
    from spectrotation.site_cli import combine

    parts = dict(burst=1e-4, speckle=0.0016, perspective=0.0, lens=0.0, row=0.0)
    hangs = [[[0, k, 0], [4000, k, 10]] for k in range(5)]
    rng = np.random.default_rng(0)
    files = [
        _wires_file(tmp_path / f"p{k}.json", 0.3 + rng.normal(0, 3e-4), hangs[k], glare=(100 + 3 * k, 200), parts=parts)
        for k in range(5)
    ]
    c = combine(files)
    assert c["terms"]["speckle (per camera pose)"] == pytest.approx(0.0016)
    assert c["chi2"] >= 0
    with pytest.raises(ValueError, match="same burst"):
        combine([files[0], files[0]])
    w = json.loads(files[1].read_text())
    w["theta_gravity_budget"]["terms"] = {"string sag (estimate)": 0.001}
    files[1].write_text(json.dumps(w))
    with pytest.raises(ValueError, match="different estimates"):
        combine(files)


def test_smr_line_vertical_pair_is_stable(site):
    """The SMR reference line taken from a vertical pair: no 180 deg flips, and a small Monte Carlo error."""
    out, truth, res = site
    pts = faro.read_points(out / "faro.csv")
    smr = [pts[f"grid{i}"].xyz for i in (2, 3, 4, 1)]  # grid2 - grid3 is vertical in the synthetic scene
    ends = [pts["string_low"].xyz, pts["string_high"].xyz]
    screen = [pts[f"screen{i}"].xyz for i in range(1, 5)] + ends
    w = faro.wires_with_errors(ends, screen, smr, res["string_vs_wire_normal_deg"], 0.002, point_errs=None)
    assert -90 < w["theta_smr_deg"] <= 90
    assert w["errors_deg"]["theta_smr_deg"]["faro_points"] < 0.05


def test_combine_wrap_and_unequal_shared_errors(tmp_path):
    """Angles between lines wrap at +-90: two hangs at +89.995 and -89.996 are 0.009 deg apart, not 180. A camera with
    a larger row-model error gets less weight, never more error than inverse-variance weights."""
    from spectrotation.site_cli import _inv, combine

    parts = dict(burst=0.001, speckle=0.0, perspective=0.0, lens=0.0, row=0.0)
    h = [[[0, k, 0], [4000, k, 10]] for k in range(2)]
    c = combine(
        [
            _wires_file(tmp_path / "w1.json", 89.995, h[0], parts=parts),
            _wires_file(tmp_path / "w2.json", -89.996, h[1], parts=parts),
        ]
    )
    assert abs(abs(c["mean_deg"]) - 89.9995) < 1e-6 and c["stat_deg"] < 0.002
    # the bursts and hangs are reported on the mean's side of the wrap (the figure draws them together)
    assert all(abs(b["value_deg"] - c["mean_deg"]) < 0.01 for b in c["bursts"])
    assert all(abs(h["value_deg"] - c["mean_deg"]) < 0.01 for h in c["hangs"])
    at90 = combine(
        [
            _wires_file(tmp_path / "x1.json", 90.0, h[0], parts=parts),
            _wires_file(tmp_path / "x2.json", 90.0 - 1e-9, h[1], parts=parts),
        ]
    )
    assert at90["mean_deg"] == pytest.approx(90.0)  # (-90, 90]
    w = json.loads((tmp_path / "x1.json").read_text())
    w["wires"]["errors_deg"]["theta_gravity_deg"]["photos_parts"]["lens"] = float("nan")
    (tmp_path / "x1.json").write_text(json.dumps(w))
    with pytest.raises(ValueError, match="not usable"):
        combine([tmp_path / "x1.json", tmp_path / "x2.json"])
    hangs = [[[0, k, 0], [4000, k, 10]] for k in range(4)]
    files = []
    for k in range(4):
        for cam, row in (("cam A", 5e-4), ("cam B", 1.5e-3)):
            pk = dict(burst=3e-4, speckle=0.0, perspective=0.0, lens=0.0, row=row)
            g = (100 + 50 * k + (900 if cam == "cam B" else 0), 200)
            files.append(
                _wires_file(tmp_path / f"u{k}{cam[-1]}.json", 0.3 + 1e-5 * k, hangs[k], camera=cam, glare=g, parts=pk)
            )
    c = combine(files)
    w = np.array(list(c["weights"].values()))
    assert w[0::2].sum() > w[1::2].sum()  # camera A, the smaller shared error, weighs more
    from spectrotation import site_cli

    rows = [site_cli._read_wires(f, "theta_gravity_deg") for f in files]
    R = site_cli._shares(rows)
    C = sum(R[k] * np.outer(*[[r["sig"][k] for r in rows]] * 2) for k in R)
    wiv = 1 / np.diag(C)
    wiv /= wiv.sum()
    assert c["stat_deg"] <= np.sqrt(wiv @ C @ wiv) * (1 + 1e-6)
    assert np.all(np.linalg.eigvalsh(_inv(C)) > 0)


def test_combine_one_burst_is_its_own_budget(tmp_path):
    from spectrotation.site_cli import combine

    parts = dict(burst=0.001, speckle=0.0015, perspective=0.002, lens=0.0005, row=0.0003)
    c = combine([_wires_file(tmp_path / "a.json", 0.3, [[0, 0, 0], [4000, 0, 10]], parts=parts, smr_e=0.002)])
    assert c["stat_deg"] == pytest.approx(np.sqrt(sum(x**2 for x in parts.values()) + 0.001**2 + 0.002**2))


def test_smr_order_does_not_matter(site):
    out, truth, res = site
    pts = faro.read_points(out / "faro.csv")
    smr = [pts[f"grid{i}"].xyz for i in range(1, 5)]
    ends = [pts["string_low"].xyz, pts["string_high"].xyz]
    screen = [pts[f"screen{i}"].xyz for i in range(1, 5)] + ends
    a = faro.wires(ends, screen, smr, res["string_vs_wire_normal_deg"])
    b = faro.wires(ends, screen, [smr[1], smr[0]] + smr[2:], res["string_vs_wire_normal_deg"])
    assert a["theta_smr_deg"] == pytest.approx(b["theta_smr_deg"], abs=1e-12)


def test_unknown_estimate_name_is_refused(tmp_path):
    from spectrotation.site_cli import ESTIMATES_GRAVITY, _est

    f = tmp_path / "e.json"
    f.write_text(json.dumps({"string sagg": 0.001}))
    with pytest.raises(ValueError, match="unknown"):
        _est(f, ESTIMATES_GRAVITY)
    f.write_text(json.dumps({"string sag": 0.0008, "SMR seating": 0.001}))
    est = _est(f, ESTIMATES_GRAVITY)
    assert est["string sag"] == 0.0008 and "SMR seating" not in est


def test_line_angles_wrap():
    """Row directions near +-180 deg (a row pointing left) are one line, not two 360 deg apart."""
    from types import SimpleNamespace

    rows = [
        SimpleNamespace(direction=np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]))
        for a in (179.999, -179.999, 0.001)
    ]
    a = burst._line_angles(rows)
    assert np.ptp(a) == pytest.approx(0.002, abs=1e-9)


def test_principal_point_of_the_other_orientation_is_refused():
    from spectrotation.camera import Camera

    cam = Camera(f_px=8000, cx=3120, cy=2080)  # measured on landscape 6240 x 4160 frames
    assert cam.centre((6240, 4160))[0] == 3120
    with pytest.raises(ValueError, match="orientation"):
        cam.centre((4160, 6240))


def test_row_model_term_with_another_q(tmp_path):
    """A red laser (or another grid) has another q: the row-model variant fixes q at the burst's own value, so the
    term stays small instead of measuring the difference from the green-laser q."""
    truth = synth.make_burst(tmp_path, n_photos=3, scene=synth.Scene(q=0.0307), seed=4)
    paths = [tmp_path / p for p in truth["photos"]]
    res, _ = burst.measure_burst(paths, tmp_path / "marks.json", tmp_path / "camera.json", log=lambda *a: None)
    assert res["geometry"]["q"] == pytest.approx(0.0307, rel=0.01)
    assert res["terms_deg"]["row_model"] < 0.0005
    assert res["string_vs_wire_normal_deg"] == pytest.approx(truth["delta_deg"], abs=3 * res["error_deg"])


def test_row_only_burst(tmp_path):
    from spectrotation import synth

    truth = synth.make_burst(tmp_path, n_photos=3)
    m = burst.Marks.load(tmp_path / "marks.json")
    m.string = []
    res, _ = burst.measure_burst(
        sorted(tmp_path.glob("SYN_*.png")), m, str(tmp_path / "camera.json"), log=lambda *a: None
    )
    assert "string_vs_wire_normal_deg" not in res
    assert abs(res["psi_deg"]) == pytest.approx(truth["psi_deg"], abs=0.01)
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


@pytest.fixture(scope="module")
def split(tmp_path_factory):
    out = tmp_path_factory.mktemp("split")
    truth = synth.make_burst(out, n_photos=3, seed=5, n_dark=5)
    res, _ = burst.measure_burst(
        [out / p for p in truth["photos"]],
        out / "marks.json",
        out / "camera.json",
        log=lambda *a: None,
        row_paths=[out / p for p in truth["dark_photos"]],
    )
    return truth, res


def test_split_burst(split):
    """Dark frames for the row, lit frames for the string and the square (the site checklist's burst)."""
    truth, res = split
    assert res["string_vs_wire_normal_deg"] == pytest.approx(truth["delta_deg"], abs=0.002)
    assert res["split"]["pose"]["glare_shift_px"] < 0.5
    assert res["checks"][0][0] == "ok" and "pose" in res["checks"][0][1]
    assert len(res["split"]["per_lit_photo"]) == len(truth["photos"])


def test_split_burst_camera_turned(tmp_path):
    """The camera turned 0.02 deg between the dark and the lit frames: flagged bad, and the turn is measured."""
    truth = synth.make_burst(tmp_path, n_photos=2, seed=6, n_dark=3, bump=(0, 0, 0.02))
    res, _ = burst.measure_burst(
        [tmp_path / p for p in truth["photos"]],
        tmp_path / "marks.json",
        tmp_path / "camera.json",
        log=lambda *a: None,
        row_paths=[tmp_path / p for p in truth["dark_photos"]],
    )
    assert res["checks"][0][0] == "bad"
    assert abs(res["split"]["pose"]["turn_deg"]) == pytest.approx(0.02, abs=0.003)
    assert res["split"]["pose"]["corrected_deg"] == pytest.approx(truth["delta_deg"], abs=0.003)


def test_square_from_other_frames(tmp_path):
    """The square measured in separate frames (`--square-photos`) gives the same perspective as in the photos."""
    truth = synth.make_burst(tmp_path, n_photos=3, seed=8)
    ph = [tmp_path / p for p in truth["photos"]]
    kw = dict(log=lambda *a: None)
    res, _ = burst.measure_burst(ph, tmp_path / "marks.json", tmp_path / "camera.json", **kw)
    res2, data = burst.measure_burst(ph, tmp_path / "marks.json", tmp_path / "camera.json", square_paths=ph[:2], **kw)
    assert all(d.plane is None for d in data)  # not looked for in the photos
    assert res2["square_photos"] == [p.name for p in ph[:2]]
    assert res2["string_vs_wire_normal_deg"] == pytest.approx(res["string_vs_wire_normal_deg"], abs=3e-4)
    assert res2["string_vs_wire_normal_deg"] == pytest.approx(truth["delta_deg"], abs=0.003)


def test_all_spots_saturated_never_nan(tmp_path):
    """Every spot saturated: their masks may hide the string. The result is either right or a plain error naming
    the saturation, never a silent nan (the stress sweep found nan at 8x brightness)."""
    from dataclasses import replace

    for seed in (9, 11):
        out = tmp_path / str(seed)
        truth = synth.make_burst(out, n_photos=5, seed=seed, scene=replace(synth.Scene(), spot_gain=8.0))
        try:
            res, _ = burst.measure_burst(
                [out / p for p in truth["photos"]], out / "marks.json", out / "camera.json", log=lambda *a: None
            )
        except RuntimeError as e:
            assert "saturated" in str(e)
            continue
        assert np.isfinite(res["string_vs_wire_normal_deg"]) and np.isfinite(res["error_deg"])
        assert abs(res["string_vs_wire_normal_deg"] - truth["delta_deg"]) < 3 * res["error_deg"]


def test_string_clicked_by_hand(site):
    """Fallback: points clicked along the string (1 px scatter) instead of the tracer."""
    out, truth, _ = site
    sc_ = synth.Scene()
    sc = sc_.build()
    rng = np.random.default_rng(1)
    f = np.linspace(0.25, 0.75, 8)[:, None]
    pts = sc_.project(sc, sc["string"][0] * (1 - f) + sc["string"][1] * f) + rng.normal(0, 1.0, (8, 2))
    m = burst.Marks.load(out / "marks.json")
    m.string, m.string_points = [], pts.round(1).tolist()
    res, _ = burst.measure_burst([out / p for p in truth["photos"]], m, out / "camera.json", log=lambda *a: None)
    e = res["terms_deg"]["string clicked by hand (coarse)"]
    assert 0.002 < e < 0.1
    assert res["string_vs_wire_normal_deg"] == pytest.approx(truth["delta_deg"], abs=3 * res["error_deg"])
    assert res["fallbacks"]["string_clicked"]


def test_typed_tilt(site):
    """Fallback: no square, the camera tilt typed in with its error."""
    out, truth, res0 = site
    tilt = tuple(round(v, 1) for v in res0["geometry"]["camera_tilt_deg"])
    res, _ = burst.measure_burst(
        [out / p for p in truth["photos"]],
        out / "marks.json",
        out / "camera.json",
        log=lambda *a: None,
        tilt=(tilt, 0.3),
    )
    assert "perspective (typed tilt)" in res["terms_deg"]
    assert res["string_vs_wire_normal_deg"] == pytest.approx(truth["delta_deg"], abs=0.003)


def test_lens_follows_one_edge():
    """Two parallel edges 8 px apart whose strengths swap along the line (a window's glass and its frame):
    each segment alone can lock onto either; the followed line stays on one, and the lens fit straightens it."""
    from spectrotation.camera import Camera
    from spectrotation.io import Photo
    from spectrotation.lens import fit_lens, line_points

    size, cam = (2400, 3600), Camera(f_px=4000, k1=0.04)
    yy, xx = np.mgrid[0:3600, 150:650].astype(float)
    xn = cam.undistort(np.c_[xx.ravel(), yy.ravel()], size)
    u = xn[:, 0] * 4000 + 1200  # undistorted px
    v = xn[:, 1] * 4000 + 1800
    w = (np.abs(v - 1800) > 500).astype(float)  # the first edge is stronger except in the middle third
    img = 40 + (90 + 60 * w) * (u > 420) + (40 + 110 * (1 - w)) * (u > 428)
    rgb = np.zeros((3600, 2400, 3), np.float32)
    rgb[:, 150:650] = (img.reshape(xx.shape) + np.random.default_rng(0).normal(0, 1.0, xx.shape))[..., None]
    ph = Photo(path=Path("synthetic.png"), rgb=rgb, scale=(1.0, 1.0))
    x0 = (420 - 1200) / 4000
    ends = cam.distort(np.array([[x0, -0.38], [x0, 0.38]]), size)
    P_follow = line_points(ph, ends[0], ends[1])
    P_free = line_points(ph, ends[0], ends[1], follow=0)
    r = fit_lens([P_follow, P_follow[::2]], size, 4000)  # one line: straightness only (k1 poorly fixed)
    assert r["rms_after_px"] < 0.3
    resid = lambda P: np.std(np.polyval(np.polyfit(P[:, 1], P[:, 0], 3), P[:, 1]) - P[:, 0])  # noqa: E731
    assert resid(P_follow) < 0.3 < resid(P_free)


def test_string_removed_frames(tmp_path):
    """The checklist's string-removed frames: the row with and without the string agree (the synthetic string does
    not touch the spots), and the comparison is reported as a check."""
    truth = synth.make_burst(tmp_path, n_photos=3, seed=7, n_nostring=3)
    res, _ = burst.measure_burst(
        [tmp_path / p for p in truth["photos"]],
        tmp_path / "marks.json",
        tmp_path / "camera.json",
        log=lambda *a: None,
        nostring_paths=[tmp_path / p for p in truth["nostring_photos"]],
    )
    sp = res["string_pull"]
    assert abs(sp["difference_deg"]) < max(3 * sp["error_deg"], 0.001)
    assert res["checks"][-1][0] == "ok" and "without it" in res["checks"][-1][1]
