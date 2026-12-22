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
    ax.set_ylim(-2.3, 7.0)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.add_patch(Polygon([[-5, -1.4], [5, -1.4], [5, 6.8], [-5, 6.8]], fc="#f4f4f4", ec=GREY, lw=1))
    # the wires are near horizontal, so the row runs up and down the screen (as in panel b)
    m = np.arange(-9, 10)
    t = 0.27 * m * (1 + 0.004 * m**2)
    xc, yc = 1.0, 2.7
    ax.plot(xc + 0.012 * t**2, yc + t, "o", ms=4, color=GREEN)  # the row bends a little (beam tilt psi)
    ax.plot(xc, yc, "o", ms=13, color=GREEN, alpha=0.35)
    ax.text(xc + 0.45, yc, "zero order", fontsize=9, ha="left", va="center", color="#555555")
    ax.text(xc + 0.45, -0.3, "diffraction row", fontsize=10, color=GREEN, ha="left", va="center")
    ax.plot([xc, xc], [-1.2, 6.6], "--", color=GREY, lw=1)
    ax.text(xc + 0.15, 6.45, "wire normal", fontsize=9, color="#555555", va="center")
    d = np.radians(4.0)  # the string, angle exaggerated; counterclockwise of the wire normal (top leans left)
    yb, yt, xb = -1.0, 6.4, -0.6
    ax.plot([xb, xb - np.tan(d) * (yt - yb)], [yb, yt], "-", color=NAVY, lw=2)
    ax.text(xb - np.tan(d) * (yt - yb) - 0.2, yt - 0.2, "string", fontsize=10, color=NAVY, ha="right", va="top")
    ax.plot([xb, xb], [yb, 3.2], ":", color=GREY, lw=1.2)
    ax.add_patch(Arc((xb, yb), 8.4, 8.4, theta1=90, theta2=94.0, color=RED, lw=1.8))
    ax.text(xb - 0.25, 3.25, r"$\delta$", fontsize=14, color=RED, ha="right", va="bottom")
    sq = np.array([[2.6, 4.6], [4.0, 4.6], [4.0, 6.0], [2.6, 6.0]])
    ax.add_patch(Polygon(sq, fc="none", ec=NAVY, lw=1.6))
    ax.text(3.3, 4.4, "printed square\n(camera tilt)", fontsize=9, ha="center", va="top")
    ax.set_title("(a) the screen, seen from the camera", fontsize=11, loc="left")
    ax.text(
        0,
        -1.95,
        r"photos give $\delta$: string vs wire normal, counterclockwise +",
        fontsize=10,
        ha="center",
        color=RED,
    )

    # (b) the chain, from the side
    bx = fig.add_axes([0.52, 0.04, 0.46, 0.86])
    bx.set_xlim(-0.5, 10.5)
    bx.set_ylim(-2.3, 7.0)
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
