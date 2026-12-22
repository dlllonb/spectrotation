"""Shared figure style for every standard plot (agreed in docs/earlier_plots.md)."""

import matplotlib

MAIN = "#1b3a6b"  # results
COMP = "#9a9a9a"  # totals, comparisons
TRUE = "#c23b22"  # flagged photos, encoder, targets
MODEL = "#4fa3e0"  # model curve drawn over photos

RC = {
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": True,
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.6,
    "legend.frameon": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
}


def use():
    """Apply the style globally."""
    matplotlib.rcParams.update(RC)


def context():
    """The style as a context manager: `with style.context(): ...`."""
    return matplotlib.rc_context(RC)
