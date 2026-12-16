"""Guided session, first prototype (v0.2; design: docs/GUIDED_WORKFLOW.md): steps 2-3, the wall model.

    python -m spectrotation.guide <session-folder>            # interactive: boxes around the boards, confirm, fit
    python -m spectrotation.guide <session-folder> --run      # non-interactive rerun from session.json

session.json (in the folder; written by hand, must exist): {"cameras": {cam: {"boards_photo": path, "f_nominal_px": f}},
                               "board": {"squares": [9, 7], "square_mm": 25.0},
                               "board_labels": [label, ...]  (optional; default B1, B2, ...),
                               "board_boxes": {cam: {label: [x0, x1, y0, y1]}}  (written by the interactive step)}
Interactive: per camera, drag a box around a board and press enter; the corners are found (boards.find_checker) and
drawn; press a to accept (the board gets the next label of board_labels), r to redo, d when done with this camera.
Accept the boards in the SAME ORDER in every camera: a label must name the same physical board in every camera.
Every accepted box is written to session.json (board_boxes), so --run needs no display.
Output: wall_model.json only (focal lengths, k1, per-board residuals, leave-one-board-out spread with >= 4 boards;
bundle.fit raises if its rms exceeds max_rms, 3 px); printed warnings for a warped board (rms > 3x the median) and a
focal length > 5 % off nominal (lens corrected in camera?). Errors (missing session.json, < 3 common boards) raise
in wall_step and end the command line with a message.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import boards as BD
from . import bundle as BU


def _load_gray(path, size=None):
    from .calibrate import _gray
    from .io import load

    return _gray(load(path, full_size=size) if size else load(path))


def _session(folder):
    p = os.path.join(folder, "session.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} not found: write it first (cameras, boards_photo, f_nominal_px; see "
                                "python -m spectrotation.guide --help)")
    s = json.load(open(p))
    if not s.get("cameras"):
        raise ValueError(f"{p}: no \"cameras\" entry")
    return p, s


def _save(p, s):
    json.dump(s, open(p, "w"), indent=1)


def pick_boards(gray, squares, existing=None, labels=None):
    """Interactive box selection on one image; returns {label: box} of accepted boards. Accepted boards get the
    next unused name of labels (default B1, B2, ...), so no terminal input is needed inside the figure."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import RectangleSelector

    boxes = dict(existing or {})
    names = list(labels or [])

    def next_label():
        for lab in names:
            if lab not in boxes:
                return lab
        k = 1
        while f"B{k}" in boxes:
            k += 1
        return f"B{k}"
    state = dict(box=None, found=None)
    fig, ax = plt.subplots(figsize=(13, 8.5))
    ax.imshow(gray, cmap="gray")
    ax.set_title("drag a box around a board, enter: find corners, a: accept, r: redo, d: done")
    art = []

    def clear():
        while art:
            art.pop().remove()
        fig.canvas.draw_idle()

    def onselect(e1, e2):
        state["box"] = [min(e1.xdata, e2.xdata), max(e1.xdata, e2.xdata), min(e1.ydata, e2.ydata),
                        max(e1.ydata, e2.ydata)]

    def onkey(ev):
        if ev.key == "enter" and state["box"]:
            clear()
            d = BD.find_checker(gray, state["box"], squares)
            state["found"] = d
            if d is None:
                ax.set_title("not found: redraw the box (larger, the whole sheet inside)")
            else:
                art.append(ax.plot(d["px"][:, 0], d["px"][:, 1], ".", color="#c23b22", ms=3)[0])
                ax.set_title(f"{len(d['px'])} corners, rms {d['rms_px']:.2f} px: a accept, r redo")
            fig.canvas.draw_idle()
        elif ev.key == "a" and state["found"] is not None:
            label = next_label()
            print(f"accepted board {label}")
            boxes[label] = [int(round(v)) for v in state["box"]]
            x0, x1, y0, y1 = boxes[label]
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "-", color="#4fa3e0", lw=1)
            ax.text(x0, y0, label, color="#4fa3e0", va="bottom")
            art.clear()
            state.update(box=None, found=None)
            fig.canvas.draw_idle()
        elif ev.key == "r":
            clear()
            state.update(box=None, found=None)
        elif ev.key == "d":
            plt.close(fig)

    sel = RectangleSelector(ax, onselect, useblit=True, interactive=True)  # noqa: F841 (kept alive)
    fig.canvas.mpl_connect("key_press_event", onkey)
    plt.show()
    return boxes


def wall_step(folder, interactive=True):
    """Boards -> corners -> two-camera (or more) bundle -> wall_model.json in the session folder.
    Raises FileNotFoundError (no session.json) or ValueError (fewer than 3 boards seen by every camera)."""
    p, s = _session(folder)
    sq = tuple(s.get("board", {}).get("squares", (9, 7)))
    smm = float(s.get("board", {}).get("square_mm", 25.0))
    s.setdefault("board_boxes", {})
    corners, size = {}, None
    for cam, cs in s["cameras"].items():
        g = _load_gray(cs["boards_photo"], tuple(cs["size"]) if "size" in cs else None)
        size = (g.shape[1], g.shape[0])
        if interactive:
            s["board_boxes"][cam] = pick_boards(g, sq, s["board_boxes"].get(cam), s.get("board_labels"))
            _save(p, s)
        corners[cam] = {}
        for lab, box in s["board_boxes"][cam].items():
            d = BD.find_checker(g, box, sq)
            if d is None:
                print(f"{cam} {lab}: corners not found (box {box})")
                continue
            px, obj = BD.orient_right(d["px"], d["obj"], sq)
            corners[cam][lab] = (px, obj * smm, d["rms_px"])
    common = sorted(set.intersection(*[set(v) for v in corners.values()]))
    if len(common) < 3:
        raise ValueError(f"only {len(common)} boards seen by every camera: need >= 3")
    bd = {c: {b: corners[c][b][:2] for b in common} for c in corners}
    f0 = {c: float(s["cameras"][c]["f_nominal_px"]) for c in corners}
    main = BU.fit(bd, f0, size)
    loo = BU.leave_one_out(bd, f0, size) if len(common) >= 4 else {}
    out = dict(boards=common, rms_px=main["rms"], per_board=main["per_board"],
               homography_rms_px={f"{c} {b}": corners[c][b][2] for c in corners for b in common},
               cams={c: dict(f=v["f"], f_err=v["f_err"], f_over_nominal=v["f"] / f0[c], k1=v["k1"], k1_err=v["k1_err"],
                             normal=list(map(float, v["normal"])), point_mm=list(map(float, v["point"])),
                             f_leave_one_out_sd=BU.jackknife([loo[b]["cams"][c]["f"] for b in loo]) if loo else None)
                     for c, v in main["cams"].items()})
    json.dump(out, open(os.path.join(folder, "wall_model.json"), "w"), indent=1)
    warn = [k for k, v in main["per_board"].items() if v > 3 * np.median(list(main["per_board"].values()))]
    for c, v in out["cams"].items():
        print(f"{c}: f {v['f']:.0f} px (x {v['f_over_nominal']:.3f} nominal{'; corrected lens?' if abs(v['f_over_nominal'] - 1) > 0.05 else ''}),"
              f" k1 {v['k1']:+.4f}")
    print(f"rms {main['rms']:.2f} px over {len(common)} boards" + (f"; warped? {warn}" if warn else ""))
    return out


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="spectrotation.guide", description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--run", action="store_true", help="no display: rerun from session.json")
    a = ap.parse_args(argv)
    try:
        wall_step(a.folder, interactive=not a.run)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"spectrotation.guide: {e}") from e


if __name__ == "__main__":
    main()
