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


def test_combine_keeps_shared_errors(tmp_path):
    """Errors that are the same for every hang (lens, row model, the SMR points when every hang uses the same ones,
    the perspective when the string stays on one side) are added once, not averaged down over the hangs."""
    from spectrotation.site_cli import combine

    def put(name, v, ends, side, smr):
        e = dict(
            photos=0.0015,
            faro_points=0.003,
            faro_string_screen=0.001,
            faro_smr=float(np.sqrt(0.003**2 - 0.001**2)),
            photos_parts=dict(independent=0.001, perspective=0.001, common=0.0005),
        )
        w = dict(
            wires=dict(theta_gravity_deg=v, errors_deg=dict(theta_gravity_deg=e)),
            theta_gravity_budget=dict(terms={}),
            string_ends_mm=ends,
            smr_mm=smr,
            string_side=side,
        )
        f = tmp_path / name
        f.write_text(json.dumps(w))
        return f

    smr = [[0, 0, 0], [500, 0, 0], [500, 0, 500], [0, 0, 500]]
    hangs = [[[0, k, 0], [4000, k, 10]] for k in range(4)]
    one_side = combine([put(f"h{k}.json", 0.300, hangs[k], 1, smr) for k in range(4)])
    t = one_side["terms"]
    assert t["FARO SMR points (same points each hang)"] == pytest.approx(np.sqrt(0.003**2 - 0.001**2))
    assert t["photos: lens, row model, row screen (same each hang)"] == pytest.approx(0.0005)
    assert t["photos: perspective (string on one side of the row)"] == pytest.approx(0.001)
    assert one_side["stat_deg"] == pytest.approx(np.hypot(0.001, 0.001) / 2)
    # the string on both sides: the perspective averages down; SMRs re-measured each hang: they average down too
    moved = [[[x + k, y, z] for x, y, z in smr] for k in range(4)]
    both = combine([put(f"g{k}.json", 0.300, hangs[k], (-1) ** k, moved[k]) for k in range(4)])
    assert set(both["terms"]) == {"hangs (4, scatter-checked)", "photos: lens, row model, row screen (same each hang)"}
    assert both["stat_deg"] == pytest.approx(np.sqrt(0.001**2 + 0.001**2 + 0.001**2 + 0.003**2 - 0.001**2) / 2)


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
