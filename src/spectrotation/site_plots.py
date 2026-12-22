"""Figures for the site method: one point per figure, the key number large."""

from __future__ import annotations


import numpy as np

from . import style

GREEN = "#3a9a3a"
INK = "#222222"


def _deg(v, sig=2):
    nd = max(sig - 1 - int(np.floor(np.log10(abs(v)))), 0) if v else 0
    return f"{v:.{nd}f}"


def _pm(v, e):
    """Value and error with the error's decimals (2 significant digits of the error)."""
    es = _deg(e)
    nd = len(es.split(".")[1]) if "." in es else 0
    return f"{v:.{nd}f} $\\pm$ {es}"


def string_figure(res, title="String vs wire normal"):
    """Left: one photo, face-on, the across direction stretched (spots, the fitted conical row, the wire normal,
    the string). Right: the value per photo (R, G, B) and the burst mean with its error."""
    import matplotlib.pyplot as plt

    base = res["_base"]
    seen = [k for k, r in enumerate(base) if r.get("string_face")] or list(range(len(base)))
    i = seen[len(seen) // 2]  # the middle photo of those with the string traced
    f = base[i]["fit"]
    with style.context():
        fig = plt.figure(figsize=(10, 4.2))
        ax = fig.add_axes([0.06, 0.14, 0.5, 0.7])
        use = f.orders != 9999
        t, s = f.t[use], f.s[use]
        tt = np.linspace(t.min(), t.max(), 400)
        ref = f.across[0] + f.across[1] * tt  # the wire normal
        # across is plotted as -s: the fit's (t, s) frame is mirrored against the camera's view (image y runs down),
        # so -s draws the screen as the camera sees it, turned to put the row along x (counterclockwise stays so)
        row = -(f.model_s(tt) - ref)
        y0 = float(row[np.argmin(np.abs(tt))])  # draw the wire normal through the middle of the row
        ax.plot(t, -(s - (f.across[0] + f.across[1] * t)), "o", ms=4, color=GREEN, label="spots")
        ax.plot(tt, row, "-", color="#9a9a9a", lw=1.2, label="row model")
        ax.axhline(y0, color="#9a9a9a", ls="--", lw=1, label="wire normal")
        ch = "G" if "G" in base[i].get("string_face", {}) else next(iter(base[i].get("string_face", {})), None)
        if ch:
            ts_, ss_ = f.frame(base[i]["string_face"][ch])
            c = np.polyfit(ts_, ss_, 1)
            ax.plot(tt, -(np.polyval(c, tt) - ref), "-", color=INK, lw=2, label="string")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=9, handlelength=1.6)
        ax.set_xlabel("along the row (px, view square to the screen)")
        ax.set_ylabel("across (px, stretched)")
        lit = res.get("lit_photos")
        what = f"row from {res['photos'][i]}, string from {lit[0]}" if lit else f"one photo ({res['photos'][i]})"
        ax.set_title(
            f"{what.replace('_', ' ')}, face-on, from the camera's side, across stretched",
            fontsize=10,
            loc="left",
            pad=20,
        )
        bx = fig.add_axes([0.66, 0.14, 0.31, 0.7])
        names = list(res["per_photo_deg"])
        v = np.array(list(res["per_photo_deg"].values()))
        bx.plot(range(len(v)), v, "o", color=INK, ms=5)
        m, e = res["string_vs_wire_normal_deg"], res["error_deg"]
        bx.axhspan(m - e, m + e, color="#e6e6e6", lw=0)
        bx.axhline(m, color=INK, lw=1)
        bx.set_xticks(range(len(v)))
        bx.set_xticklabels([n[-4:] for n in names], rotation=90, fontsize=8)
        bx.set_xlabel(("lit photo (string)" if lit else "photo") + "; band: total error of the mean")
        bx.set_ylabel("string vs wire normal (deg)")
        bx.set_title(f"{title}: {_pm(m, e)} deg", fontsize=11, loc="right", pad=20)
    return fig


def budget_figure(terms: dict, total: float, title: str, target: float | None = 0.005):
    """Horizontal bars, largest first, the total last and labelled."""
    import matplotlib.pyplot as plt

    rows = sorted([(k.replace("_", " "), v) for k, v in terms.items() if v == v], key=lambda r: -r[1])
    navy = "#1b3a6b"
    with style.context():
        fig, ax = plt.subplots(figsize=(6.5, 0.45 * (len(rows) + 1) + 1.2))
        n = len(rows)
        for j, (lab, v) in enumerate(rows):
            ax.barh(n - j, v, color="#9a9a9a" if "estimate" in lab else navy, height=0.6)
        ax.barh(0, total, color=INK, height=0.7)
        ax.text(
            total + 0.02 * max(total, target or 0),
            0,
            f"{_deg(total)} deg",
            va="center",
            fontsize=11,
            zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
        )
        if target:
            ax.axvline(target, color="#c23b22", ls="--", lw=1.2)
            ax.text(target, n + 0.45, " target", color="#c23b22", ha="left", va="center", fontsize=9)
        ax.set_yticks(range(n + 1))
        ax.set_yticklabels(["total"] + [r[0] for r in rows][::-1])
        ax.set_xlabel("uncertainty (deg); navy: measured, grey: estimated")
        ax.set_xlim(0, max(total, target or 0) * 1.45)
        ax.set_title(title, fontsize=11, loc="left")
    return fig


def encoder_figure(enc, faro_deg, m, flagged=()):
    """FARO minus encoder with the map (top) and what is left after it (bottom)."""
    import matplotlib.pyplot as plt

    x = np.asarray(enc)
    y = np.asarray(faro_deg) - x
    y = y - y.mean()
    with style.context():
        fig, (ax, bx) = plt.subplots(2, 1, figsize=(7, 5), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
        ax.plot(m["curve_x"], m["curve_deg"], "-", color="#9a9a9a", lw=2)
        ax.plot(x, y, "o", ms=3.5, color=INK)
        ax.set_ylabel("FARO minus encoder (deg)")
        h = m["heldout_rms_deg"]
        bx.axhspan(-h, h, color="#e6e6e6", lw=0)
        keep = np.ones(len(x), bool)
        keep[list(flagged)] = False
        from . import faro

        r = y - (faro._design(x, m["order"]) @ np.asarray(m["coef"]))
        r = r - np.median(r[keep])
        bx.plot(x[keep], r[keep], "o", ms=3.5, color=INK)
        if len(flagged):
            for a_ in (ax, bx):
                yy = y if a_ is ax else r
                a_.plot(x[~keep], yy[~keep], "o", ms=5, mfc="none", mec="#c23b22", mew=1.2)
            bx.text(
                0.01,
                0.95,
                "red: far off the map, not used (check them)",
                transform=bx.transAxes,
                va="top",
                fontsize=9,
                color="#c23b22",
            )
        bx.set_ylabel("after the map (deg)")
        bx.set_xlabel("encoder (deg)")
        bx.set_xticks(range(0, 361, 90))
        ax.set_title(
            f"encoder map: {m['order']} harmonics; after it {_deg(h)} deg rms (held out)", fontsize=11, loc="left"
        )
    return fig


def combine_figure(c, label):
    """Each burst (grouped by hang) with its own error, the combined value and its total error."""
    import matplotlib.pyplot as plt

    h = c.get("bursts") or [dict(r, hang=i + 1) for i, r in enumerate(c["hangs"])]
    with style.context():
        fig, ax = plt.subplots(figsize=(6.5, 0.4 * len(h) + 1.9))
        y = np.arange(len(h))[::-1] + 1
        ax.axvspan(c["mean_deg"] - c["error_deg"], c["mean_deg"] + c["error_deg"], color="#e6e6e6", lw=0)
        ax.axvline(c["mean_deg"], color=INK, lw=1)
        ax.errorbar(
            [r["value_deg"] for r in h],
            y,
            xerr=[r["error_deg"] for r in h],
            fmt="o",
            color="#1b3a6b",
            ms=5,
            capsize=0,
            lw=1.2,
        )
        ax.set_yticks(y)
        ax.set_yticklabels(
            [f"hang {r['hang']}: " + (r["label"].replace("_", " ") or str(i + 1)) for i, r in enumerate(h)]
        )
        ax.set_xlabel(f"{label.lower()} (deg); bars: each burst, photos and FARO; band: total error")
        ax.ticklabel_format(axis="x", useOffset=False)  # full values on the axis (no "+9e1" offset label)
        ax.set_title(f"{label}: {_pm(c['mean_deg'], c['error_deg'])} deg", fontsize=11, loc="left")
    return fig
