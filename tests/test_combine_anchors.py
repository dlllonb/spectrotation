"""joint(anchors=...): the zero and absolute angles, and the error of an anchor reached through a weak link."""
import numpy as np

from spectrotation.combine import joint


def _run(vals, err, conv=0.0):
    """A minimal results.json: settings {L: rotation, rotation_err, budget}, no photos."""
    st = {L: dict(rotation=v, rotation_err=float(np.hypot(err, conv)), photos=[],
                  budget={"Image-to-grid conversion": conv}) for L, v in vals.items()}
    return dict(settings=st, photos={})


def test_no_anchors_unchanged():
    runs = {"a": _run({"1": 0.0, "2": 0.5, "3": -0.2}, 0.01)}
    J = joint(runs)
    assert "absolute" not in J
    assert abs(J["settings"]["2"]["rotation"] - 0.5) < 1e-9


def test_zero_and_weak_link():
    # run a: 1 -> 2 (precise); run b: 2 -> 3 with a weak link 0.1; anchors on 1 (zero +0.3) and on 3
    runs = {"a": _run({"1": 0.0, "2": 0.5}, 0.001), "b": _run({"2": 0.0, "3": 1.0}, 0.1)}
    anchors = [dict(name="A", setting="1", value=0.3, err=0.1), dict(name="B", setting="3", value=1.8, err=0.1)]
    J = joint(runs, order=["1", "2", "3"], anchors=anchors)
    # the anchor on 3 is reached through the 0.1 link: weights 1/0.1^2 and 1/(0.1^2 + 0.1^2)
    z_a, z_b = 0.3, 1.8 - 1.5
    w_a, w_b = 1 / 0.01, 1 / 0.02
    # anchors agree with the chain exactly here (both zeros 0.3), so chi2 = 0
    assert abs(J["zero"]["value"] - (w_a * z_a + w_b * z_b) / (w_a + w_b)) < 1e-6
    assert J["chi2"] < 1e-6
    assert abs(J["zero"]["err"] - 1 / np.sqrt(w_a + w_b)) < 1e-4
    # absolute angle of 3 = zero + rotation, with the correlated error (not a plain sum in quadrature)
    a3 = J["absolute"]["3"]
    assert abs(a3["angle"] - 1.8) < 1e-6
    full = joint(runs, order=["1", "2", "3"], anchors=anchors)
    assert a3["err"] < np.hypot(full["settings"]["3"]["err"], full["zero"]["err"])


def test_disagreeing_anchors_raise_chi2():
    runs = {"a": _run({"1": 0.0, "2": 0.5}, 0.001)}
    anchors = [dict(name="A", setting="1", value=0.3, err=0.1), dict(name="B", setting="2", value=0.5, err=0.1)]
    J = joint(runs, order=["1", "2"], anchors=anchors)
    assert abs(J["chi2"] - (0.3 / np.sqrt(0.02)) ** 2) < 1e-3
    assert J["dof"] == 1
    assert abs(J["anchors"][0]["residual_sigma"] - 0.15 / 0.1) < 1e-3


def test_common_component():
    # two anchors on the same setting sharing a 0.09 component (of 0.1 each): the zero's error stays near 0.09
    # instead of 0.1 / sqrt(2), and their difference is tested against the independent part only
    runs = {"a": _run({"1": 0.0, "2": 0.5}, 0.001)}
    e_ind = np.sqrt(0.1**2 - 0.09**2)
    an = [dict(name="A", setting="1", value=0.30, err=0.1, common={"depth": 0.09}),
          dict(name="B", setting="2", value=0.80, err=0.1, common={"depth": 0.09})]
    J = joint(runs, order=["1", "2"], anchors=an)
    assert abs(J["zero"]["err"] - np.sqrt(0.09**2 + e_ind**2 / 2)) < 2e-3
    an[1]["value"] = 0.80 + 0.1
    J = joint(runs, order=["1", "2"], anchors=an)
    assert abs(J["chi2"] - 0.1**2 / (2 * e_ind**2)) < 0.05
