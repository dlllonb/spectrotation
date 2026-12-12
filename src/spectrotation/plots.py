"""The standard plots (docs/plots.md). Each function returns the matplotlib Figure; `save_all` writes them as PNG."""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

from . import style
from .geometry import Model


def _num(x, fmt):
    """Number for mathtext labels; non-finite values (e.g. an infinite geometry error) shown as ?."""
    return format(x, fmt) if np.isfinite(x) else "?"


def _minor(ax, x=True):
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    if x:
        ax.xaxis.set_minor_locator(AutoMinorLocator())


def _stretch(a, lo=0.5, hi=99.7, gamma=0.6):
    l, h = np.percentile(a, [lo, hi])
    return (255 * np.clip((a - l) / max(h - l, 1e-6), 0, 1) ** gamma).astype(np.uint8)


def _screen(model, px):
    u, v = model.screen_uv(px)
    return u, -v  # (along, up), mm


def _rectify(model, img, u_rng, h_rng, mm_per_px=1.0, angle=0.0):
    """The photo re-projected onto the screen plane, on axes turned by `angle` (rad) from the screen's (along, up)."""
    import cv2

    uu = np.arange(u_rng[0], u_rng[1], mm_per_px)
    hh = np.arange(h_rng[1], h_rng[0], -mm_per_px)
    U, Hh = np.meshgrid(uu, hh)
    up = -model.v
    e1 = np.cos(angle) * model.h + np.sin(angle) * up
    e2 = -np.sin(angle) * model.h + np.cos(angle) * up
    P = model.d * model.n[None, :] + U.reshape(-1, 1) * e1[None, :] + Hh.reshape(-1, 1) * e2[None, :]
    q = model.project(P).astype(np.float32).reshape(U.shape + (2,))
    return cv2.remap(img, q[..., 0], q[..., 1], cv2.INTER_LINEAR)


def _table(ax, rows, dy=0.105, bold_first=False):
    ax.axis("off")
    for i, (k, v, bold) in enumerate(rows):
        y = 1 - i * dy
        if bold:
            ax.text(0.0, y, "$\\mathbf{" + k.replace(" ", "\\ ") + "}$", fontsize=9, va="top", transform=ax.transAxes)
            ax.text(
                1.0, y, "$\\mathbf{" + v.strip("$") + "}$", fontsize=9, va="top", ha="right", transform=ax.transAxes
            )
        else:
            ax.text(0.0, y, k, fontsize=8.5, va="top", transform=ax.transAxes)
            ax.text(1.0, y, v, fontsize=8.5, va="top", ha="right", transform=ax.transAxes)


# ================================================================== m1 single-image result
def single_photo(res, photo, targets, cal, geometry=None):
    """m1: face-on screen view with centroids, model and chord; model - centroid per order; the result."""
    S = Model(cal)
    p, anc, orders, pix = res.fit.params, res.fit.anchor, res.orders, res.pix
    u_raw, h_raw = _screen(S, pix)
    ang = np.arctan2(np.polyfit(u_raw, h_raw, 1)[0], 1.0)  # the spectrum's direction on the screen
    ca, sa = np.cos(ang), np.sin(ang)

    def scr(px):  # screen coordinates along / across the spectrum (so a rolled camera still gives a level view)
        u, h = _screen(S, px)
        return u * ca + h * sa, -u * sa + h * ca

    zu, zh = scr(S.predict(p, [0.0], anc))
    u0, h0 = zu[0], zh[0]
    cu, ch = scr(pix)
    mf = np.linspace(orders.min() - 0.5, orders.max() + 0.5, 1500)
    mu, mh = scr(S.predict(p, mf, anc))
    gu, gh = scr(targets.pix) if targets.pix is not None else (np.array([]), np.array([]))
    allu = np.r_[mu, gu]
    U0, U1, H0, H1 = allu.min() - 150, allu.max() + 150, h0 - 110, h0 + 110
    face = _rectify(S, _stretch(photo.rgb), (U0, U1), (H0, H1), angle=ang) if not photo.resaved else None
    pu, ph = scr(S.predict(p, orders, anc))
    along, across = pu - cu, ph - ch
    with style.context():
        fig = plt.figure(figsize=(7.4, 4.6))
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.36, wspace=0.28)
        ax = fig.add_subplot(gs[0, :])
        X = lambda u: (np.asarray(u) - u0) / 1000
        Y = lambda h: np.asarray(h) - h0
        if face is not None:
            ax.imshow(face, extent=(X(U0), X(U1), Y(H0), Y(H1)), aspect="auto")
        ax.plot(X(mu), Y(mh), "-", color=style.MODEL, lw=0.9, label="Model", zorder=2)
        ax.plot(
            X(cu),
            Y(ch),
            "o",
            ms=3.0,
            mfc="none",
            mec="white" if face is not None else style.MAIN,
            mew=0.7,
            label="Spot centroids",
            zorder=3,
        )
        ax.plot(X(zu), Y(zh), "x", ms=5, color="white" if face is not None else style.MAIN, mew=1.0, zorder=3)
        if len(gu):
            ax.plot(X(gu), Y(gh), "--", color=style.TRUE, lw=0.9, zorder=1)
            ax.plot(X(gu), Y(gh), "D", ms=4.5, color=style.TRUE, label="Targets and chord", zorder=4)
        ax.set_xlim(X(U0), X(U1))
        ax.set_ylim(Y(H0), Y(H1))
        ax.set_xlabel("Along the spectrum from the 0th order (m)", labelpad=1)
        ax.set_ylabel("Across (mm)")
        ax.legend(
            loc="lower right",
            fontsize=7.5,
            ncol=3,
            frameon=True,
            framealpha=0.85,
            edgecolor="none",
            handletextpad=0.3,
            borderpad=0.3,
        )
        ax.text(0.005, 0.95, "(a)", transform=ax.transAxes, va="top", color="white" if face is not None else "k")
        ab = fig.add_subplot(gs[1, 0])
        ab.plot(orders, along, "o", ms=3.5, color=style.MAIN, mfc="white", mew=0.8, label="Along spectrum")
        ab.plot(orders, across, "s", ms=3.5, color=style.MAIN, label="Across spectrum")
        ab.axhline(0, color="0.75", lw=0.5, ls=(0, (4, 3)))
        ab.set_xlabel("Order $m$")
        ab.set_ylabel("Model $-$ centroid (mm)")
        lim = max(3.0, 1.2 * np.max(np.abs(np.r_[along, across])))
        ab.set_ylim(-lim, 1.2 * lim)
        ab.legend(loc="lower center", fontsize=7.5, handletextpad=0.2, ncol=2)
        _minor(ab)
        ab.text(0.03, 0.95, "(b)", transform=ab.transAxes, va="top")
        ac = fig.add_subplot(gs[1, 1])
        rms = float(np.sqrt(np.mean(along**2 + across**2)))
        g = geometry["Total"] if geometry else None
        rows = [
            ("Photo", res.photo.replace("IMG_", "").replace("_", " "), False),
            ("Grid angle vs chord", f"${res.theta_deg:+.4f}^\\circ$", True),
            ("  statistical (fit)", f"$\\pm{_num(res.stat_err_deg, '.4f')}^\\circ$", False),
        ]
        if g is not None:
            rows.append(("  geometry", f"$\\pm{_num(g, '.4f')}^\\circ$", False))
        rows += [
            ("Grid to screen", f"${res.describe['grid_to_screen_m']:.2f}$ m", False),
            ("Target separation", f"${res.target_separation_m:.2f}$ m", False),
            ("Saturated spots", f"{res.n_saturated} of {len(orders)}", False),
            ("Orders used", f"{len(orders)} (${orders.min()}$ to ${orders.max():+d}$)", False),
            ("Fit rms", f"{rms:.2f} mm", False),
            ("Flags", textwrap.fill(", ".join(res.flags), 34) if res.flags else "none", False),
        ]
        _table(ac, rows)
        ac.text(-0.05, 1.0, "(c)", transform=ac.transAxes, va="top", ha="right")
    return fig


# ================================================================== m2 per-photo angles
def _set_axes(ax, names, settings):
    labels = list(dict.fromkeys(settings[n] for n in names))
    bounds = [-0.5]
    for L in labels:
        bounds.append(bounds[-1] + sum(settings[n] == L for n in names))
    for k, L in enumerate(labels):
        if k:
            ax.axvline(bounds[k], color="0.85", lw=0.5)
        ax.text(
            0.5 * (bounds[k] + bounds[k + 1]),
            0.97,
            L,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8.5,
        )
    return labels, bounds


def photo_angles(multi):
    """m2: every photo's angle vs the chord, multiple images (filled) and single image (open); flagged in red."""
    names = list(multi.photos)
    settings = {n: multi.photos[n]["setting"] for n in names}
    with style.context():
        fig, ax = plt.subplots(figsize=(6.6, 3.5))
        labels, bounds = _set_axes(ax, names, settings)
        for i, n in enumerate(names):
            p = multi.photos[n]
            col = style.TRUE if p["flags"] else style.MAIN
            ax.errorbar(
                i - 0.12,
                p["combined"],
                multi.sigma_single / np.sqrt(max(1, len(names))),
                fmt="o",
                ms=4.5,
                color=col,
                elinewidth=0.8,
            )
            ax.errorbar(
                i + 0.12,
                p["single"],
                multi.sigma_single,
                fmt="o",
                ms=4,
                color=col,
                mfc="white",
                mew=0.9,
                elinewidth=0.8,
            )
        for k, L in enumerate(labels):
            s = multi.settings[L]
            ax.hlines(s["theta"], bounds[k] + 0.1, bounds[k + 1] - 0.1, color=style.MAIN, lw=0.9, ls="--", zorder=0)
            ax.text(
                0.5 * (bounds[k] + bounds[k + 1]),
                s["theta"] - 0.02,
                f"${_num(s['theta'], '+.3f')}$\n$\\pm{_num(s['theta_err'], '.3f')}$",
                ha="center",
                va="top",
                fontsize=8.5,
                color=style.MAIN,
            )
        ax.axhline(0, color="0.75", lw=0.5, ls=(0, (4, 3)), zorder=0)
        ax.errorbar([], [], fmt="o", ms=4.5, color=style.MAIN, label="Multiple images")
        ax.errorbar([], [], fmt="o", ms=4, color=style.MAIN, mfc="white", mew=0.9, label="Single image")
        ax.plot([], [], "o", ms=4.5, color=style.TRUE, label="Flagged")
        hd, lb = ax.get_legend_handles_labels()
        k = [lb.index(x) for x in ("Multiple images", "Single image", "Flagged")]
        ax.legend([hd[i] for i in k], [lb[i] for i in k], loc="lower left", ncol=3, fontsize=8, handletextpad=0.3)
        ax.set_xticks(range(len(names)), [n.replace("IMG_", "") for n in names], rotation=55, fontsize=8)
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_ylabel("Grid angle rel. to chord (deg)")
        v = [multi.photos[n]["combined"] for n in names] + [multi.photos[n]["single"] for n in names]
        v = np.asarray(v, float)
        v = v[np.isfinite(v)] if np.isfinite(v).any() else np.zeros(1)
        pad = max(0.1, 0.35 * np.ptp(v))
        ax.set_ylim(min(v) - pad, max(v) + 0.6 * pad)
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    return fig


# ================================================================== m3 rotations w.r.t. the first setting
def rotations(multi, encoder=None):
    """m3: rotation of every setting w.r.t. the first; photos (flagged in red), setting means with total errors,
    residual panel; encoder line and value when given (comparison only)."""
    labels = list(multi.settings)
    first = labels[0]
    t1 = multi.settings[first]["theta"]
    with style.context():
        fig, (ax, az) = plt.subplots(
            2,
            1,
            figsize=(max(3.6, 0.9 * len(labels) + 0.8), 4.0),
            sharex=True,
            gridspec_kw=dict(height_ratios=[2.3, 1], hspace=0.06),
        )
        res_all = []
        for k, L in enumerate(labels):
            s = multi.settings[L]
            ns = [n for n, p in multi.photos.items() if p["setting"] == L]
            xf = k - 0.16 + 0.05 * (np.arange(len(ns)) - (len(ns) - 1) / 2)
            for x, n in zip(xf, ns):
                col = style.TRUE if multi.photos[n]["flags"] else style.MAIN
                v = multi.photos[n]["combined"] - t1
                ax.plot(x, v, "o", ms=3, mfc="none", mec=col, mew=0.7)
                res_all.append((x, v - s["rotation"], col))
            err = s["rotation_err"] or None
            ax.errorbar(
                k + 0.06,
                s["rotation"],
                yerr=err,
                fmt="o",
                ms=4.5,
                color=style.MAIN,
                elinewidth=0.8,
                capsize=2,
                zorder=5,
            )
            az.errorbar(k + 0.06, 0, yerr=err, fmt="o", ms=4.5, color=style.MAIN, elinewidth=0.8, capsize=2, zorder=5)
            if encoder and L in encoder and first in encoder:
                e = -(encoder[L] - encoder[first])
                ax.hlines(e, k - 0.32, k + 0.32, color=style.TRUE, lw=1.1, zorder=4)
                az.hlines(e - s["rotation"], k - 0.32, k + 0.32, color=style.TRUE, lw=1.1, zorder=4)
            if L != first:
                txt = f"${_num(s['rotation'], '+.3f')}^\\circ$\n$\\pm{_num(s['rotation_err'], '.3f')}^\\circ$"
                ax.annotate(
                    txt,
                    (k, s["rotation"]),
                    xytext=(0, 14 if not encoder else 25),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color=style.MAIN,
                    linespacing=1.3,
                    bbox=dict(fc="white", ec="none", pad=0.3),
                    zorder=6,
                )
                if encoder and L in encoder:
                    ax.annotate(
                        f"${-(encoder[L] - encoder[first]):+.3f}^\\circ$",
                        (k, s["rotation"]),
                        xytext=(0, 12),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        color=style.TRUE,
                    )
            else:
                ax.annotate(
                    "reference",
                    (k, 0),
                    xytext=(0, 12),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.5,
                    color=style.MAIN,
                )
        lim = max(0.008, 1.3 * np.max([multi.settings[L]["rotation_err"] for L in labels]))
        if encoder and first in encoder:  # keep every encoder line inside the residual panel
            enc_res = [-(encoder[L] - encoder[first]) - multi.settings[L]["rotation"] for L in labels if L in encoder]
            lim = max(lim, 1.25 * np.max(np.abs(enc_res)))
        lo = -2 * lim
        for x, v, col in res_all:
            if v > lo + 0.06 * 3 * lim:
                az.plot(x, v, "o", ms=3, mfc="none", mec=col, mew=0.7)
            else:
                az.plot(x, lo + 0.06 * 3 * lim, "v", ms=3.5, color=col, mew=0)
        for a in (ax, az):
            a.axhline(0, color="0.75", lw=0.5, ls=(0, (4, 3)), zorder=0)
            a.yaxis.set_minor_locator(AutoMinorLocator())
        ax.errorbar([], [], yerr=1, fmt="o", ms=4.5, color=style.MAIN, elinewidth=0.8, capsize=2, label="Setting mean")
        ax.plot([], [], "o", ms=3, mfc="none", mec=style.MAIN, mew=0.7, label="Individual photos")
        ax.plot([], [], "o", ms=3, mfc="none", mec=style.TRUE, mew=0.7, label="Flagged")
        if encoder:
            ax.plot([], [], "-", color=style.TRUE, lw=1.1, label="Encoder")
        ax.legend(loc="lower left", handletextpad=0.2, labelspacing=0.25, borderaxespad=0.4, fontsize=8)
        ax.set_ylabel(f"Rotation w.r.t. {first} (deg)")
        vals = [multi.settings[L]["rotation"] for L in labels]
        span = max(0.3, np.ptp(vals))
        ax.set_ylim(min(vals) - 0.8 * span, max(vals) + 1.15 * span)
        az.set_ylabel("Residual (deg)")
        az.set_ylim(lo, lim)
        az.set_xticks(range(len(labels)), labels)
        az.tick_params(axis="x", which="both", top=False)
        ax.tick_params(axis="x", which="both", bottom=False, top=False)
        az.set_xlim(-0.5, len(labels) - 0.5)
        fig.align_ylabels([ax, az])
    return fig


# ================================================================== m4 measured - encoder, every pair
def encoder_pairs(report):
    """m4: measured minus encoder for every pair of settings (multiple images)."""
    P = report["pairs"]
    with style.context():
        fig, ax = plt.subplots(figsize=(max(4.0, 0.8 * len(P) + 1.2), 3.0))
        for i, p in enumerate(P):
            ax.errorbar(i, p["difference"], p["error"], fmt="o", ms=4.5, color=style.MAIN, elinewidth=0.8)
        ax.axhline(0, color=style.TRUE, lw=0.9, ls="--", label="Encoder")
        ax.set_xticks(range(len(P)), [f"{a} $-$ {b}".replace("Set ", "") for a, b in (p["settings"] for p in P)])
        ax.set_xlim(-0.5, len(P) - 0.5)
        ax.set_xlabel("Settings compared")
        ax.set_ylabel("Measured $-$ encoder (deg)")
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.legend(loc="upper right", fontsize=8)
    return fig


# ================================================================== m6 error budgets
def budget(items: dict, title: str):
    """m6: one budget, largest term first, total as a grey bar on top, values written past the bars."""
    items = dict(items)
    total = items.pop("Total")
    rows = [("Total", total)] + sorted(items.items(), key=lambda t: -t[1] if np.isfinite(t[1]) else -np.inf)
    fin = [v for _, v in rows if np.isfinite(v)]
    top = max(fin) if fin else 1.0  # an infinite term (e.g. a one-board calibration) is drawn as ? at the axis end
    rows_plot = [(k, v if np.isfinite(v) else top) for k, v in rows]
    with style.context():
        fig, ax = plt.subplots(figsize=(3.9, 0.28 * len(rows) + 0.9))
        y = np.arange(len(rows))[::-1]
        ax.barh(y, [v for _, v in rows_plot], height=0.62, color=[style.COMP] + [style.MAIN] * (len(rows) - 1))
        for yy, (_, v), (_, vp) in zip(y, rows, rows_plot):
            ax.text(vp + 0.015 * top, yy, f"${_num(v, '.4f')}^\\circ$", va="center", ha="left", fontsize=8)
        ax.set_yticks(y, [k for k, _ in rows], fontsize=8.5)
        ax.tick_params(axis="y", which="both", left=False, right=False)
        ax.set_xlim(0, 1.32 * top)
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlabel("Uncertainty (deg)")
        ax.set_title(title, fontsize=9.5)
    return fig


# ================================================================== m7 calibration
def calibration(cal, report, board_photo):
    """m7: board detections (used in colour, unused grey) and the fitted geometry."""
    fit = report["reference_fit"]
    D = Model(cal).describe(fit.params, fit.anchor)
    with style.context():
        fig = plt.figure(figsize=(7.6, 3.0))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=0.12)
        ax = fig.add_subplot(gs[0])
        ax.imshow(_stretch(board_photo.rgb), extent=(0, cal.size[0], cal.size[1], 0))
        for b, p in report["boards"].items():
            c = p["corners"]
            ax.plot(c[:, 0], c[:, 1], ".", ms=1.6, color="#f2c14e" if p["used"] else "0.6")
            ax.text(
                c[:, 0].mean(),
                c[:, 1].min() - 40,
                f"{b} ({p['n_corners']})" + ("" if p["used"] else ", not used"),
                color="white" if p["used"] else "0.75",
                fontsize=8,
                ha="center",
                va="bottom",
            )
        allc = np.vstack([p["corners"] for p in report["boards"].values()])
        ax.set_xlim(max(0, allc[:, 0].min() - 700), min(cal.size[0], allc[:, 0].max() + 700))
        ax.set_ylim(min(cal.size[1], allc[:, 1].max() + 600), max(0, allc[:, 1].min() - 600))
        ax.set_xlabel("$x$ (px)")
        ax.set_ylabel("$y$ (px)")
        ax.tick_params(labelsize=7.5)
        ax.text(0.03, 0.97, "(a)", transform=ax.transAxes, va="top", color="white")
        ac = fig.add_subplot(gs[1])
        used = [p for p in report["boards"].values() if p["used"]]
        rows = [
            ("Reference photo", Path(cal.reference_photo).stem.replace("IMG_", ""), False),
            ("Focal length", f"{cal.f_px:.0f} px", False),
            ("Camera yaw vs screen", f"${D['camera_yaw_deg']:+.2f}^\\circ$", False),
            ("Camera to screen", f"{D['camera_to_screen_m']:.2f} m", False),
            ("Grid to screen", f"{D['grid_to_screen_m']:.2f} m", False),
            ("Beam yaw vs screen", f"${D['beam_yaw_deg']:+.2f}^\\circ$", False),
            ("Grid tilt (vertical)", f"${D['grid_vertical_tilt_deg']:+.2f}^\\circ$", False),
            ("$\\lambda/d$", f"{D['lambda_over_d']:.5f}", False),
            ("Board reprojection", ", ".join(f"{p['reproj_px']:.2f}" for p in used) + " px", False),
        ]
        _table(ac, rows)
        ac.text(-0.02, 1.0, "(b)", transform=ac.transAxes, va="top", ha="right")
    return fig


def save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with style.context():  # tick labels are made at draw time: draw in the style too
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return Path(path)
