"""Marking a photo by hand: the zero order, the row, the string and the rectangle(s). Rough clicks are enough; every
position is refined automatically (row.py, strings.py, rectify.py).

Opens a window; each step is named in the window title. Zoom with the toolbar (magnifier), then turn it off and click.
Keys: Enter = done with this step (e.g. no more rectangles), Backspace = undo the last click.
Split burst (dark frames for the row, lit frames for the string): --lit LIT_PHOTO opens the lit photo for the string
and the square. --string-points: click points along the string instead (a fallback when it cannot be traced).
Without a screen, write marks.json by hand from any image viewer's pixel read-out (see Marks in burst.py).
"""

from __future__ import annotations

import numpy as np

from .burst import Marks
from .io import load

STEPS = [
    ("zero_order", 1, "1/5  click the ZERO ORDER: the centre of the beam's glare"),
    ("row_point", 1, "2/5  click any point FAR ALONG THE ROW (a spot near one end)"),
    ("string", 2, "3/5  click TWO POINTS ON THE STRING, far apart"),
    ("rectangle", 4, "4/5  click the 4 CORNERS of the printed square, in order around it (Enter: none)"),
    ("rectangle2", 4, "5/5  optional: a second rectangle's 4 corners (Enter: done)"),
]
POINTS_STEP = (
    "string_points",
    -1,
    "3/5  click 6-10 POINTS ALONG THE STRING, spread over its length (zoom in for each; Enter: done)",
)


def _window(ph, show_step):
    import matplotlib.pyplot as plt

    img = ph.rgb[::show_step, ::show_step] / 255.0
    img = np.clip(img / max(np.percentile(img, 99.5), 1e-3), 0, 1) ** 0.6  # brighten a dark laser photo
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(img, extent=(0, ph.rgb.shape[1], ph.rgb.shape[0], 0))
    ax.set_axis_off()
    return fig, ax


def mark(photo_path, out_path, show_step=4, lit_path=None, string_points=False) -> Marks:
    """Interactive marking of one photo of a burst; writes out_path (marks.json). `lit_path`: a split burst; the
    zero order and the row are marked on `photo_path` (a dark frame), the string and the square on `lit_path`.
    `string_points`: click points along the string instead of two (a fallback when the tracer cannot follow it)."""
    import matplotlib.pyplot as plt

    ph = load(photo_path)
    lit = load(lit_path) if lit_path else ph
    steps = [POINTS_STEP if (k == "string" and string_points) else (k, n, t) for k, n, t in STEPS]
    fig, ax = _window(ph, show_step)
    got = {}
    for key, n, prompt in steps:
        if key == "string" or key == "string_points":
            if lit is not ph:
                plt.close(fig)
                fig, ax = _window(lit, show_step)
        fig.suptitle(prompt, fontsize=11)
        fig.canvas.draw()
        pts = plt.ginput(n, timeout=0, show_clicks=True)
        if key == "string_points" and len(pts) < 4:
            raise SystemExit("at least 4 points along the string are needed; nothing written")
        if n > 0 and len(pts) < n:
            if key.startswith("rectangle"):
                break
            raise SystemExit(f"step '{key}' needs {n} click(s); nothing written")
        got[key] = [[round(x, 1), round(y, 1)] for x, y in pts]
        ax.plot(*np.array(pts).T, "+", color="red", ms=14, mew=2)
        if key.startswith("rectangle"):
            ax.plot(*np.array(pts + pts[:1]).T, "-", color="red", lw=1)
    plt.close(fig)
    m = Marks(
        zero_order=got["zero_order"][0],
        row_point=got["row_point"][0],
        string=got.get("string", []),
        string_points=got.get("string_points", []),
        rectangles=[got[k] for k in ("rectangle", "rectangle2") if k in got],
        photo=ph.path.name,
        lit_photo=lit.path.name if lit is not ph else "",
    )
    m.save(out_path)
    return m
