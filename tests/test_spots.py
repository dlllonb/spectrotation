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
