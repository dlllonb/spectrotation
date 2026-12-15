"""Order numbering on synthetic rows (no photos needed)."""

import numpy as np

from spectrotation import spots as sp


def _row(step_scale=2.2, s=0.0266, m=np.r_[-12:-1, 2:20]):
    t = np.tan(np.arcsin(m * s))
    return 3000 + step_scale * 3600 * t / (1 + 0.05 * t), m


def test_numbering_with_wide_steps_and_ghosts():
    """A pattern ~2x wider than 12-10 (cam1 of 12-11), with two ghost spots a third of a step from real ones and a
    missing order: every real spot gets its order, the ghosts get none."""
    x, m_true = _row()
    keep = m_true != 9  # a missing order
    x, m_true = x[keep], m_true[keep]
    step = np.median(np.diff(x))
    ghosts = np.r_[x[m_true == -4] + 0.35 * step, x[m_true == 6] + 0.33 * step]
    xa = np.r_[x, ghosts]
    order = np.argsort(xa)
    m = sp.index_orders(xa[order], 3000.0 + 25.0)  # glow peak a little off the 0th
    real = order < len(x)
    assert np.array_equal(m[real], m_true[order[real]])
    assert np.all(m[~real] == sp.NONE)



# Spot x positions (px, rounded) and 0th of three 12-11 cam1 photos whose far-side spots are smeared into two peaks
SPLIT_ROWS = {
    "IMG_7646": (1863.3, [113, 337, 540, 753, 989, 1164, 1399, 1773, 1840, 2228, 2463, 2660, 2871, 3088, 3242, 3332,
                          3538, 3784, 4010, 4262, 4512, 4799, 5061, 5326, 5639, 5939], 17),
    "IMG_7694": (1996.5, [36, 239, 465, 668, 878, 1099, 1233, 1308, 1498, 1962, 2351, 2567, 2635, 2794, 2998, 3201,
                          3456, 3672, 3909, 4142, 4388, 4638, 4910, 5187, 5461, 5771, 6070], 17),
    "IMG_7735": (2691.5, [110, 315, 537, 732, 950, 1140, 1350, 1542, 1737, 1931, 2140, 2335, 2687, 3123, 3352, 3545,
                          3754, 3831, 3952, 4198, 4417, 4639, 4858, 5115, 5353, 5615, 5900, 6197], 15),
}


def test_numbering_with_split_peaks():
    """A smeared spot split into two peaks must not halve the step (before the fix: ..., 7, -, -, -, 12, 14, 16 and
    the rest unnumbered). One of the two peaks keeps the order; every spot beyond gets the next order."""
    for name, (x0, x, m_last) in SPLIT_ROWS.items():
        m = sp.index_orders(np.asarray(x, float), x0)
        right = m[(m != sp.NONE) & (m > 0)]
        assert np.array_equal(right, np.arange(2, m_last + 1)), name
        assert m[-1] == m_last, name


def test_gauss_jac_matches_numeric():
    from scipy.optimize._numdiff import approx_derivative

    from spectrotation.spots import gauss_jac, gauss_model

    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:15, 0:21].astype(float)
    xx, yy = xx.ravel(), yy.ravel()
    for _ in range(5):
        p = np.array([rng.uniform(50, 200), rng.uniform(8, 12), rng.uniform(5, 9), rng.uniform(1, 4),
                      rng.uniform(0.8, 3), rng.uniform(-1.2, 1.2), rng.uniform(0, 10), rng.uniform(-1, 1),
                      rng.uniform(-1, 1)])
        num = approx_derivative(lambda q: gauss_model(q, xx, yy), p, method="3-point")
        assert np.allclose(gauss_jac(p, xx, yy), num, rtol=1e-5, atol=1e-6)


def test_order_curve_fit_unchanged_by_analytic_jacobian():
    """The order curve fitted with the analytic Jacobian matches a fit with finite differences."""
    from scipy.optimize import least_squares

    s, x0 = 0.0266, 3100.0
    m = np.r_[-20:0, 1:22].astype(float)
    t = np.tan(np.arcsin(m * s))
    x = x0 + 4000 * t / (1 + 0.05 * t) + np.random.default_rng(1).normal(0, 0.5, len(m))
    f = sp._order_curve(m, x, x0)
    assert f is not None
    sc = np.ptp(x)
    model = lambda p, mm: p[0] + p[1] * np.tan(np.arcsin(mm * p[3])) / (1 + p[2] * np.tan(np.arcsin(mm * p[3])))  # noqa: E731
    b0 = np.polyfit(np.tan(np.arcsin(m * s)), x, 1)[0]
    res = lambda p: np.r_[(model(p, m) - x) / sc, 0.1 * (model(p, np.r_[0.0]) - x0) / sc]  # noqa: E731
    ref = least_squares(res, [x0, b0, 0.0, s], x_scale=[sc, abs(b0) + 1, 0.1, s])
    mm = np.linspace(-25, 25, 11)
    assert np.max(np.abs(f(mm) - model(ref.x, mm))) < 1e-3


def test_photo_laser_cached_and_read_only():
    """Photo.laser / clipped are computed once and returned read-only (shared between callers)."""
    from pathlib import Path

    import pytest

    from spectrotation.io import Photo

    rgb = np.random.default_rng(0).uniform(0, 255, (20, 30, 3)).astype(np.float32)
    ph = Photo(path=Path("x.jpg"), rgb=rgb, scale=(1.0, 1.0))
    a = ph.laser("green")
    assert np.array_equal(a, rgb[..., 1] - 0.5 * (rgb[..., 0] + rgb[..., 2]))
    assert np.array_equal(ph.laser("red"), rgb[..., 0] - 0.5 * (rgb[..., 1] + rgb[..., 2]))
    assert ph.laser("green") is not a and np.shares_memory(ph.laser("green"), a)
    with pytest.raises(ValueError):
        a[0, 0] = 1.0
    assert np.array_equal(ph.clipped(), (rgb >= 250).any(axis=2))


def _photo_with_row(x0_true=1000.0, step=60.0, y=300.0, radius={0: 9, -1: 6, 1: 6}):
    """Synthetic photo: a row of saturated discs (orders -10..10), the 0th the largest; and its spot table without the
    central three orders (as the detector leaves them out), with the glow-peak 0th one order off."""
    from pathlib import Path

    from spectrotation.io import Photo

    rgb = np.zeros((600, 2000, 3), np.float32)
    yy, xx = np.mgrid[:600, :2000]
    ks = np.arange(-10, 11)
    for k in ks:
        r = radius.get(int(k), 4)
        rgb[(xx - (x0_true + k * step)) ** 2 + (yy - y) ** 2 <= r * r] = 255.0
    keep = np.abs(ks) >= 2
    xs = x0_true + ks[keep] * step
    rows = np.c_[xs, np.full(len(xs), y), np.full(len(xs), 100.0), np.full((len(xs), 2), 2.0),
                 np.full(len(xs), 10.0), np.zeros(len(xs)), np.full((len(xs), 2), np.nan)]
    return Photo(path=Path("synthetic.png"), rgb=rgb, scale=(1.0, 1.0)), rows


def test_zeroth_moves_onto_the_brightest_order():
    """Glow peak one order to the right of the 0th (12-14 cam2): the 0th estimate moves onto the brightest disc and
    the numbering is right; a glow peak already on the 0th is left alone."""
    photo, rows = _photo_with_row()
    wrong = sp.Spots.from_rows(rows, 1000.0 + 60.0, 300.0)
    assert sp.index_orders(wrong.x, wrong.x0)[wrong.x > 1000.0].min() != 2  # numbered one order off
    fixed = sp.recentre_on_brightest(photo, wrong)
    assert abs(fixed.x0 - 1000.0) < 2.0
    m = sp.index_orders(fixed.x, fixed.x0)
    assert np.array_equal(m, np.round((fixed.x - 1000.0) / 60.0).astype(int))
    right = sp.Spots.from_rows(rows, 1003.0, 300.0)
    assert sp.recentre_on_brightest(photo, right).x0 == 1003.0


def test_zeroth_not_moved_by_stray_pixels_or_off_frame_orders():
    """A dim (unclipped) 0th with a few stray clipped pixels at +1 stays put; a row whose central orders fall off the
    frame (negative coordinates) does not wrap the count window around the frame."""
    photo, rows = _photo_with_row(radius={0: 0, -1: 0, 1: 1, -2: 0, 2: 1, -3: 0, 3: 1})  # <= 5 clipped px each
    spots = sp.Spots.from_rows(rows, 1003.0, 300.0)
    assert sp.recentre_on_brightest(photo, spots).x0 == 1003.0
    photo, rows = _photo_with_row(x0_true=1000.0, y=300.0)
    off = rows.copy()
    off[:, 1] = -400.0  # spot table placed above the frame: every window off the frame
    spots = sp.Spots.from_rows(off, 1060.0, -400.0)
    assert sp.recentre_on_brightest(photo, spots).x0 == 1060.0

