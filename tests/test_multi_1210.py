"""Multiple images on the 12-10 fixtures (spot tables + the 12-10 camera registrations, no photos needed): the
rotations reproduce the blind result, and the flags pick out the photos the blind analysis left out."""

import json
from pathlib import Path

import numpy as np
import pytest

from spectrotation import spots as sp
from spectrotation.geometry import Calibration
from spectrotation.multi import analyse
from spectrotation.reference import Targets
from spectrotation.register import Registration
from spectrotation.single import Options, measure_spots

F = Path(__file__).parent / "fixtures"
LEGACY = Options(positions="fit", weights="distance", sigma=(0.3, 2.0), order_share=1.0, saturated_excludes=True,
                 conversion="linear")


@pytest.fixture(scope="module")
def inputs():
    cal = Calibration.from_json(F / "calibration_1210.json")
    SP = json.load(open(F / "spots_1210.json"))
    TG = json.load(open(F / "targets_1210.json"))
    MU = json.load(open(F / "multi_1210.json"))
    names = list(TG["photos"])
    spots = {
        n: sp.Spots.from_rows(
            [[np.nan if v is None else v for v in r] for r in SP[n]["rows"]], SP[n]["x0"], SP[n]["y0"]
        )
        for n in names
    }
    regs = {
        n: Registration(np.array(p["H"]), np.array(p["H_rot"]), np.zeros(3), 0.0, p["n_patches"], 0.0, 0.0)
        for n, p in MU["photos"].items()
    }
    tg = {n: Targets.from_pixels(*TG["photos"][n]["targets_px"]) for n in names}
    settings = {n: f"Set {TG['photos'][n]['set']}" for n in names}
    return cal, names, spots, regs, tg, settings, MU


def run(inputs, options):
    cal, names, spots, regs, tg, settings, MU = inputs
    singles = {n: measure_spots(spots[n], tg[n], cal, options=options, photo=n) for n in names}
    return analyse(
        names,
        settings,
        spots,
        regs,
        singles,
        cal,
        tg[MU["reference"]],
        reference=MU["reference"],
        lit={n: MU["photos"][n]["lit"] for n in names},
        resaved={n: MU["photos"][n]["resaved"] for n in names},
        options=options,
    )


@pytest.fixture(scope="module")
def legacy(inputs):
    return run(inputs, LEGACY)


def test_conversion_factor(inputs, legacy):
    MU = inputs[-1]
    assert legacy.factor == pytest.approx(MU["factor"], abs=0.002)
    assert legacy.factor_sys == pytest.approx(MU["factor_sys"], abs=0.003)


def test_rotations_reproduce_blind_result(inputs, legacy):
    MU = inputs[-1]
    for s, exp in MU["rotations"].items():
        got = legacy.settings[f"Set {s}"]
        assert got["rotation"] == pytest.approx(exp["value"], abs=0.0003), s
        assert got["rotation_err"] == pytest.approx(exp["total_err"], abs=0.0005), s


def test_flags(legacy):
    f = {n: p["flags"] for n, p in legacy.photos.items()}
    for n in ("7583", "7585", "7590"):
        assert "re-saved at lower resolution" in f[n]
    assert any("weak spectrum" in x for x in f["7584"])
    assert any("too few outer orders" in x for x in f["7584"])  # only 2 of the fixed orders: not compared
    main = sorted(n for n, x in f.items() if not x)
    assert main == [
        "7581",
        "7582",
        "7586",
        "7587",
        "7588",
        "7589",
        "7592",
        "7593",
        "7594",
    ]  # the blind analysis's photos


def test_combined_is_consistent(legacy):
    """Combined angles = common zero + relative angle; setting rotations = differences of combined setting means."""
    for p in legacy.photos.values():
        if np.isfinite(p["delta"]):
            assert p["combined"] == pytest.approx(legacy.zero + p["delta"])
    s = legacy.settings
    assert s["Set 2"]["theta"] - s["Set 1"]["theta"] == pytest.approx(s["Set 2"]["rotation"], abs=1e-9)
    assert legacy.zero_err > legacy.geometry["Total"]


def test_default_options_agree(inputs, legacy):
    """Package-default single-image settings change the absolute angles a little; the rotations only through the
    conversion factor (the reference photo's model fit)."""
    new = run(inputs, Options(order_share=1.0, saturated_excludes=True,
                 conversion="linear"))
    for L in legacy.settings:
        assert new.settings[L]["rotation"] == pytest.approx(legacy.settings[L]["rotation"], abs=2e-4)
        assert new.settings[L]["theta"] == pytest.approx(legacy.settings[L]["theta"], abs=0.002)


def test_selection_defaults_small_effect(inputs, legacy):
    """v0.1.4 selection defaults (orders in 80 % of photos; saturation alone does not drop a photo) move the 12-10
    rotations by ~0.002 deg, well inside their 0.004-0.006 deg errors."""
    new = run(inputs, LEGACY.__class__(**{**LEGACY.__dict__, "order_share": 0.8, "saturated_excludes": False}))
    for L in legacy.settings:
        assert new.settings[L]["rotation"] == pytest.approx(legacy.settings[L]["rotation"], abs=0.003)


def test_encoder_report(legacy):
    import inspect
    from spectrotation import multi, single
    from spectrotation.report import encoder_comparison

    enc = {"Set 1": 165.6812, "Set 2": 165.5003, "Set 3": 165.9008, "Set 4": 165.6723}
    rep = encoder_comparison(legacy, enc)
    assert len(rep["pairs"]) == 6 and rep["dof"] == 3
    p21 = next(p for p in rep["pairs"] if p["settings"] == ("Set 2", "Set 1"))
    assert p21["encoder"] == pytest.approx(0.1809, abs=1e-4)
    assert abs(p21["pull"]) < 1
    assert abs(rep["zero_offset_mean"] - 165.70) < 0.02
    # encoder values never enter the analysis
    for f in (multi.analyse, multi.measure, single.measure, single.measure_spots):
        assert "encoder" not in inspect.signature(f).parameters


def test_uncompared_photo_uses_single_value(legacy):
    p = legacy.photos["7584"]
    assert np.isnan(p["image_rot"]) and np.isnan(p["crosscheck"])
    assert p["combined"] == p["single"]


def test_model_conversion_small_angles(inputs, legacy):
    """The model's conversion curve equals the linear factor for the 12-10 steps (<= 0.23 deg)."""
    new = run(inputs, LEGACY.__class__(**{**LEGACY.__dict__, "conversion": "model"}))
    for L in legacy.settings:
        assert new.settings[L]["rotation"] == pytest.approx(legacy.settings[L]["rotation"], abs=5e-4)


def test_all_photos(inputs, legacy):
    """photo_use='all' (no frame selection): the re-saved and weak 12-10 photos enter the means too. Each rotation
    stays within its own error of the blind (unflagged-only) value, and the flagged-photos term measures the move."""
    new = run(inputs, LEGACY.__class__(**{**LEGACY.__dict__, "photo_use": "all"}))
    for L, s in legacy.settings.items():
        n = new.settings[L]
        assert n["n"] >= s["n"]
        if L != "Set 1":
            assert n["rotation"] == pytest.approx(s["rotation"], abs=s["rotation_err"])
            move = abs(n["rotation"] - s["rotation"])
            assert n["budget"]["Flagged photos (in vs out)"] == pytest.approx(move, abs=2e-4)
    with pytest.raises(ValueError):
        run(inputs, LEGACY.__class__(**{**LEGACY.__dict__, "photo_use": "some"}))


def test_per_setting_scatter(inputs, legacy):
    """scatter='per_setting': rotations unchanged; the photo term uses each setting's own photos (3+), else the
    scatter pooled over the 3+ settings."""
    new = run(inputs, LEGACY.__class__(**{**LEGACY.__dict__, "scatter": "per_setting"}))
    for L, s in legacy.settings.items():
        assert new.settings[L]["rotation"] == pytest.approx(s["rotation"], abs=1e-9)
        if L != "Set 1":
            t = new.settings[L]["budget"]["Photo-to-photo scatter"]
            assert np.isfinite(t) and 0 < t < 0.02


def test_pick_reference(inputs, legacy):
    """reference='best': the first setting's photo with the most numbered orders (ties: lower rms)."""
    from spectrotation.multi import pick_reference

    cal, names, spots, regs, tg, settings, MU = inputs
    singles = {n: measure_spots(spots[n], tg[n], cal, options=LEGACY, photo=n) for n in names}
    ref = pick_reference(names, settings, singles)
    first = [n for n in names if settings[n] == settings[names[0]]]
    assert ref in first
    assert len(singles[ref].orders) == max(len(singles[n].orders) for n in first)
    assert ref != "7584"  # the weak 12-10 photo


def test_outer_orders_adapt_to_a_short_side():
    """The 0th near the frame's right edge: the right side reaches only 1200 px (no order beyond 1500 px), so its
    outer limit becomes 600 px; the long left side keeps the 1500 px limit."""
    from spectrotation.multi import outer

    ref = {m: (3000.0 + 150.0 * m, 0.0, False) for m in range(-20, 9) if m}
    o = outer(ref, 3000.0)
    assert [m for m in ref if o[m] and m > 0] == [4, 5, 6, 7, 8]
    assert [m for m in ref if o[m] and m < 0] == list(range(-20, -9))


def test_solve_network():
    """Pairs measured in both directions, with noise: the fit recovers the angles; a bad pair shows up in the
    residuals and inflates the errors (chi2/dof)."""
    from spectrotation.multi import solve_network

    true = {"A": 0.0, "B": -0.8, "C": 12.0, "D": 20.0}
    rng = np.random.default_rng(1)
    obs = [dict(ref=a, to=b, rotation=true[b] - true[a] + rng.normal(0, 0.01), photo_err=0.01)
           for a in true for b in true if a != b]
    phi, err, r, chi2, dof = solve_network(list(true), obs)
    assert dof == len(obs) - 3
    for L in true:
        assert phi[L] == pytest.approx(true[L], abs=0.02)
    assert max(abs(x) for x in r) < 4
    obs[4]["rotation"] += 0.2  # one bad pair
    phi2, err2, r2, chi2b, _ = solve_network(list(true), obs)
    assert int(np.argmax(np.abs(r2))) == 4 and chi2b > 10 * chi2
    assert err2["D"] > err["D"]


def test_network_and_absolute_errors_1210(inputs):
    """12-10 (four settings within 0.4 deg): the network agrees with the direct rotations; each setting's absolute
    error includes its rotation's error."""
    from spectrotation.multi import network

    cal, names, spots, regs, tg, settings, MU = inputs
    opt = Options()
    singles = {n: measure_spots(spots[n], tg[n], cal, options=opt, photo=n) for n in names}
    base = run(inputs, opt)
    N = network(names, settings, spots, regs, singles, cal, tg[MU["reference"]], base,
                lit={n: MU["photos"][n]["lit"] for n in names},
                resaved={n: MU["photos"][n]["resaved"] for n in names}, options=opt)
    assert N["dof"] == 3 * 4 - 3 and N["chi2"] < 3 * N["dof"]
    for L, s in base.settings.items():
        assert N["settings"][L]["rotation"] == pytest.approx(s["rotation"], abs=0.002), L
        if L != "Set 1":
            assert s["theta_err"] >= s["rotation_err"]


def test_combine_runs():
    """Two cameras, three camera positions: runs tie together through shared settings; a scale difference between
    the cameras shows up in chi2 and widens the errors."""
    from spectrotation.combine import joint

    def run(vals, first, ce=0.01):
        S = {first: dict(rotation=0.0, rotation_err=0.0, budget={})}
        for L, v in vals.items():
            S[L] = dict(rotation=v, rotation_err=float(np.hypot(0.005, ce * abs(v))),
                        budget={"Image-to-grid conversion": ce * abs(v)})
        return dict(settings=S)

    true = {"1": 0.0, "2": -0.8, "3": -0.6, "4": 19.0, "8": 0.4, "9": 8.8}
    rel = lambda ks, f, s=1.0: {k: s * (true[k] - true[f]) for k in ks}  # noqa: E731
    runs = {"c1a": run(rel(["2"], "1"), "1"), "c1b": run(rel(["9"], "8"), "8"),
            "c2a": run(rel(["2", "3", "4"], "1"), "1"), "c2b": run(rel(["1", "2", "9"], "8"), "8")}
    J = joint(runs, order=["1", "2", "3", "4", "8", "9"])
    assert not J["unconnected"]
    for L in true:
        assert J["settings"][L]["rotation"] == pytest.approx(true[L], abs=1e-6)
    runs["c2a"] = run(rel(["2", "3", "4"], "1", 1.02), "1")  # cam2 2 % scale off
    J2 = joint(runs, order=["1", "2", "3", "4", "8", "9"])
    assert J2["settings"]["4"]["rotation"] == pytest.approx(19.38, abs=0.01)  # only cam2 measured 4
    assert J2["settings"]["4"]["err"] > J["settings"]["4"]["err"]


def test_combine_covariance_within_a_run():
    """Within one run the conversion is one scale (correlated with the rotations' signs) and the first setting's
    mean is shared; between runs nothing is shared."""
    from spectrotation.combine import _cov

    obs = [dict(run="a", rotation=10.0, photo_err=0.01, conversion_err=0.1, first_err=0.004),
           dict(run="a", rotation=-5.0, photo_err=0.01, conversion_err=0.05, first_err=0.004),
           dict(run="b", rotation=10.0, photo_err=0.01, conversion_err=0.1, first_err=0.004)]
    C = _cov(obs)
    assert C[0, 0] == pytest.approx(0.01**2 + 0.1**2)
    assert C[0, 1] == pytest.approx(0.004**2 - 0.1 * 0.05)  # opposite signs: the scale moves them apart
    obs[1]["rotation"] = -0.5  # a small step: no conversion correlation (it must not set the scale)
    assert _cov(obs)[0, 1] == pytest.approx(0.004**2)
    assert C[0, 2] == 0 and C[1, 2] == 0
    assert np.all(np.linalg.eigvalsh(C) > 0)
    assert _cov(obs, photo_only=True)[0, 1] == pytest.approx(0.004**2)


def test_map_spots_moves_positions_and_keeps_order():
    """A moved camera's spots in the reference photo's pixels: positions, cores and the 0th mapped; sorted by x."""
    from spectrotation import spots as sp
    from spectrotation.multi import map_spots

    rows = [[100.0, 50.0, 1, 2, 2, 0, 0.1, np.nan, np.nan], [300.0, 60.0, 1, 2, 2, 3, 0.1, 301.0, 61.0]]
    S = sp.Spots.from_rows(rows, 200.0, 55.0)
    H = np.array([[-1.0, 0, 1000], [0, 1, 5], [0, 0, 1]])  # mirror in x, shift: the order of x flips
    M = map_spots(S, H)
    assert M.x.tolist() == [700.0, 900.0] and M.y.tolist() == [65.0, 55.0]
    assert M.x_core[0] == 699.0 and np.isnan(M.x_core[1])
    assert (M.x0, M.y0) == (800.0, 60.0)
    assert map_spots(S, np.eye(3)).x.tolist() == S.x.tolist()


def test_method_term_is_the_excess_over_statistics():
    """Single vs multiple-image rotations: the excess of their difference over the statistical errors."""
    from spectrotation.combine import method_err

    def R(single_b):
        ph = {f"a{i}": dict(single=10.0 + e, delta=0.0) for i, e in enumerate((-0.01, 0.0, 0.01))}
        ph |= {f"b{i}": dict(single=single_b + e, delta=5.0) for i, e in enumerate((-0.01, 0.0, 0.01))}
        return dict(settings={"A": dict(photos=["a0", "a1", "a2"]), "B": dict(photos=["b0", "b1", "b2"])}, photos=ph)

    assert method_err(R(15.0), "B", 5.0, 0.001) == 0.0  # agree
    st = np.sqrt(2 * (0.01**2 / 3) + 0.001**2)
    assert method_err(R(15.1), "B", 5.0, 0.001) == pytest.approx(np.sqrt(0.1**2 - st**2))
