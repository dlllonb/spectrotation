"""docs/figures/geometry.png: what is measured, in two panels. Run: python docs/figures/make_geometry.py"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyArrowPatch, Polygon

from spectrotation import style

NAVY, GREY, RED, GREEN = "#1b3a6b", "#9a9a9a", "#c23b22", "#3a9a3a"


def arrow(ax, a, b, color=NAVY, lw=1.4, ms=12, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, linestyle=ls))


with style.context():
    fig = plt.figure(figsize=(10, 4.6))

    # (a) the screen, as the camera sees it
    ax = fig.add_axes([0.02, 0.04, 0.44, 0.86])
    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-1.6, 7.0)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.add_patch(Polygon([[-5, -1.4], [5, -1.4], [5, 6.8], [-5, 6.8]], fc="#f4f4f4", ec=GREY, lw=1))
    m = np.arange(-9, 10)
    t = 0.32 * m * (1 + 0.004 * m**2)
    x_row, y_row = t, 2.6 + 0.012 * t**2  # the row bends a little (beam tilt psi)
    ax.plot(x_row, y_row, "o", ms=4, color=GREEN)
    ax.plot(0, 2.6, "o", ms=13, color=GREEN, alpha=0.35)
    ax.text(0.15, 2.05, "zero order", fontsize=9, ha="center", va="top", color="#555555")
    ax.text(-4.6, 2.05, "diffraction row", fontsize=10, color=GREEN, ha="left", va="top")
    ax.plot([-4.6, 4.6], [2.6, 2.6], "--", color=GREY, lw=1)
    ax.text(4.65, 2.6, " wire\n normal", fontsize=9, color="#555555", va="center")
    d = np.radians(4.0)  # the string, angle exaggerated
    xs = np.array([-4.5, 4.5])
    ax.plot(xs, 3.6 + np.tan(d) * xs, "-", color=NAVY, lw=2)
    ax.text(-4.4, 3.6 - np.tan(d) * 4.4 + 0.3, "string", fontsize=10, color=NAVY)
    y0 = 3.6 - np.tan(d) * 4.5
    ax.plot([-4.5, 0.5], [y0, y0], ":", color=GREY, lw=1.2)
    ax.add_patch(Arc((-4.5, y0), 9.0, 9.0, theta1=0, theta2=4.0, color=RED, lw=1.8))
    ax.text(0.1, y0 + 0.08, r"$\delta$", fontsize=14, color=RED, va="bottom")
    sq = np.array([[-3.9, 4.6], [-2.5, 4.6], [-2.5, 6.0], [-3.9, 6.0]])
    ax.add_patch(Polygon(sq, fc="none", ec=NAVY, lw=1.6))
    ax.text(-2.3, 5.3, "printed square\n(camera tilt)", fontsize=9, va="center")
    ax.set_title("(a) the screen, seen from the camera", fontsize=11, loc="left")
    ax.text(
        0,
        -0.9,
        r"photos give $\delta$: string vs wire normal, counterclockwise +",
        fontsize=10,
        ha="center",
        color=RED,
    )

    # (b) the chain, from the side
    bx = fig.add_axes([0.52, 0.04, 0.46, 0.86])
    bx.set_xlim(-0.5, 10.5)
    bx.set_ylim(-1.6, 7.0)
    bx.set_aspect("equal")
    bx.set_axis_off()
    bx.add_patch(Polygon([[0.2, 1.0], [0.9, 1.0], [0.9, 1.6], [0.2, 1.6]], fc=GREY, ec="none"))
    bx.text(0.55, 0.75, "laser", fontsize=9, ha="center", va="top")
    bx.add_patch(Polygon([[3.0, 0.2], [3.25, 0.2], [3.25, 2.4], [3.0, 2.4]], fc="#dfe6f0", ec=NAVY, lw=1.2))
    for yy in np.linspace(0.35, 2.25, 10):
        bx.plot([3.0, 3.25], [yy, yy], "-", color=NAVY, lw=0.6)
    bx.text(3.12, -0.05, "wire grid\n(SMRs on it)", fontsize=9, ha="center", va="top")
    arrow(bx, (0.9, 1.3), (3.0, 1.3), GREEN)
    bx.plot([9.0, 9.0], [-0.6, 6.4], "-", color=GREY, lw=3)
    bx.text(9.0, -0.75, "screen", fontsize=9, ha="center", va="top")
    for ang in (-20, -10, 0, 10, 20):
        a = np.radians(ang)
        bx.plot([3.25, 9.0], [1.3, 1.3 + np.tan(a) * 5.75], "-", color=GREEN, lw=0.7, alpha=0.7)
    bx.plot([8.85, 8.85], [0.2, 6.2], "-", color=NAVY, lw=2)
    bx.plot(8.85, 0.2, "o", ms=6, mfc="white", mec=RED, mew=1.5)
    bx.plot(8.85, 6.2, "o", ms=6, mfc="white", mec=RED, mew=1.5)
    bx.text(8.6, 6.25, "string ends\n(FARO)", fontsize=9, ha="right", va="center", color=RED)
    bx.plot([2.85, 2.85], [0.4, 2.2], "o", ms=5, mfc="white", mec=RED, mew=1.5)
    bx.text(2.6, 2.45, "SMRs (FARO)", fontsize=9, ha="right", color=RED)
    bx.add_patch(Polygon([[5.4, 4.2], [6.3, 4.2], [6.3, 4.8], [5.4, 4.8]], fc=GREY, ec="none"))
    bx.text(5.85, 5.0, "camera", fontsize=9, ha="center")
    arrow(bx, (6.3, 4.5), (8.7, 3.6), GREY, lw=1, ls="--")
    arrow(bx, (0.4, 6.2), (0.4, 4.6), "#555555")
    bx.text(0.6, 5.4, "gravity\n(FARO level)", fontsize=9, va="center")
    bx.set_title("(b) the chain, from the side", fontsize=11, loc="left")
    bx.text(
        5.0,
        -1.35,
        "with " + r"$\delta$" + " and the FARO points: wires vs gravity and vs the SMRs",
        fontsize=10,
        ha="center",
    )
    out = Path(__file__).with_name("geometry.png")
    fig.savefig(out, dpi=160)
    print("wrote", out)
