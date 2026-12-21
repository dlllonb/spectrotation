"""Marking a photo by hand: the zero order, the row, the string and the rectangle(s). Rough clicks are enough; every
position is refined automatically (row.py, strings.py, rectify.py).

Opens a window; each step is named in the window title. Zoom with the toolbar (magnifier), then turn it off and click.
Keys: Enter = done with this step (e.g. no more rectangles), Backspace = undo the last click.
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


def mark(photo_path, out_path, show_step=4) -> Marks:
    """Interactive marking of one photo of a burst; writes out_path (marks.json)."""
    import matplotlib.pyplot as plt

    ph = load(photo_path)
    img = ph.rgb[::show_step, ::show_step] / 255.0
    img = np.clip(img / max(np.percentile(img, 99.5), 1e-3), 0, 1) ** 0.6  # brighten a dark laser photo
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(img, extent=(0, ph.rgb.shape[1], ph.rgb.shape[0], 0))
    ax.set_axis_off()
    got = {}
    for key, n, prompt in STEPS:
        fig.suptitle(prompt, fontsize=11)
        fig.canvas.draw()
        pts = plt.ginput(n, timeout=0, show_clicks=True)
        if len(pts) < n:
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
        string=got["string"],
        rectangles=[got[k] for k in ("rectangle", "rectangle2") if k in got],
        photo=ph.path.name,
    )
    m.save(out_path)
    return m
