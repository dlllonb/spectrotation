"""One burst (several photos, camera and string not moved): the string's angle to the wire normal, with its errors and
quick-look checks.

Steps: per photo the spot row (row.py) and the string (strings.py); the burst gate on the string; the screen plane
from the marked rectangle(s) (rectify.py); then per photo and colour channel, in the face-on view, the conical row fit
and the string angle (conical.py). Photo-level work is done once; the analysis variants of the error budget only
repeat the cheap last step.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import conical, rectify, strings
from .camera import Camera, load_camera
from .io import load
from .row import measure_row

GATES = (1.5, 2.5, 4.0)  # gate widths (px) for the tracer term; the middle one is the baseline


@dataclass
class Marks:
    """Positions marked by hand on one photo of the burst (full-frame px, upright)."""

    zero_order: list  # [x, y]: centre of the beam's glare
    row_point: list  # [x, y]: any point far along the row
    string: list  # [[x, y], [x, y]]: two points on the string, far apart
    rectangles: list = field(default_factory=list)  # [[[x, y] * 4], ...]: corners in order (printed square, window)
    rectangle_tolerance_deg: float = 0.02  # how square the rectangle is (print ~0.02; window frames more)
    photo: str = ""

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        return cls(**{k: v for k, v in d.items() if not k.startswith("_")})

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.__dict__, fh, indent=1)


@dataclass
class PhotoData:
    name: str
    size: tuple
    row: object
    trace: object
    plane: object | None = None


def extract(paths, marks: Marks, camera: Camera, laser="green", log=print) -> list[PhotoData]:
    """The slow part: spots, glare, string chunks (and the rectangle edges) in every photo."""
    out = []
    for p in paths:
        ph = load(p)
        size = (ph.rgb.shape[1], ph.rgb.shape[0])
        rw = measure_row(ph, marks.zero_order, marks.row_point, laser)
        # mask around each spot along the string: saturated spots have wide halos (the 12-17 values)
        spot_r = np.where(rw.sat[rw.good] > 0, 0.45, 0.32) * rw.spacing
        tr = (
            strings.trace(ph, marks.string[0], marks.string[1], rw.xy[rw.good], spot_r=spot_r) if marks.string else None
        )
        pl = (
            rectify.plane_from_rectangles(ph, camera, marks.rectangles, marks.rectangle_tolerance_deg)
            if marks.rectangles
            else None
        )
        n_str = {c: len(tr.ch[c]["t"]) for c in "RGB"} if tr is not None else "none (row only)"
        log(f"  {ph.name}: {int(rw.good.sum())} spots ({int((rw.sat > 0).sum())} saturated), string chunks {n_str}")
        out.append(PhotoData(ph.name, size, rw, tr, pl))
        del ph
    return out


def _angles(data, gated, camera, normal, k_scale=1.0, max_order=None, q_fixed=None):
    """Per photo: {channel: string vs wire normal (deg)} plus the row fit; in the face-on view for `normal`."""
    R = rectify.rotation_to_face(normal) if normal is not None else np.eye(3)
    faced = []
    for d in data:
        to_face = lambda uv, d=d: rectify.face_on(camera.undistort(uv, d.size, k_scale), R, camera.f_px)  # noqa: E731
        faced.append((to_face, to_face(d.row.xy[d.row.good]), to_face(d.row.glare)[0]))
    # pass 1: each photo on its own; the burst's median geometry then numbers the orders in every photo the same way
    p1 = []
    for _, P, g0 in faced:
        try:
            p1.append(conical.fit_row(P, g0).params)
        except RuntimeError:
            pass
    if not p1:
        raise RuntimeError("the conical fit failed in every photo")
    p_start = np.median(np.array(p1), 0)
    rows = []
    for (to_face, P, g0), g in zip(faced, gated):
        fit = conical.fit_row(P, g0, q_fixed, max_order, p_start=p_start)
        rec = dict(fit=fit, ch={})
        for chn in "RGB":
            if chn in g:
                xy = to_face(g[chn])
                rec["ch"][chn] = conical.string_angle(fit, xy)
                rec.setdefault("string_face", {})[chn] = xy
        rows.append(rec)
    return rows


def _summary(rows, key="vs_wire_normal"):
    chans = [c for c in "RGB" if all(c in r["ch"] for r in rows)]
    M = np.array([[r["ch"][c][key] for c in chans] for r in rows])
    per_photo = M.mean(1)
    return dict(
        value=float(per_photo.mean()),
        per_photo=per_photo.tolist(),
        channels=dict(zip(chans, M.mean(0).tolist())),
        sem=float(per_photo.std(ddof=1) / np.sqrt(len(per_photo))) if len(per_photo) > 1 else float("nan"),
        channel_sd=float(M.mean(0).std(ddof=1)) if len(chans) > 1 else 0.0,
        photo_sd=float(per_photo.std(ddof=1)) if len(per_photo) > 1 else float("nan"),
    )


def _static_texture(rows):
    """Speckle: a spot pattern that is the same in every photo of the burst does not average down. Its size is the
    rms of the burst-mean across-residuals per order, less what the photo-to-photo noise leaves in a mean; it moves
    the wire normal by sigma * sqrt[(A^T A)^-1]_bb (deg)."""
    res = {}
    for r in rows:
        f = r["fit"]
        use = f.orders != conical.NOT_ORDER
        rs = f.s[use] - f.model_s(f.t[use])
        for o, v in zip(f.orders[use], rs):
            res.setdefault(int(o), []).append(v)
    n = len(rows)
    full = [v for v in res.values() if len(v) >= max(2, n // 2)]
    if len(full) < 5 or n < 2:
        return 0.0, 0.0
    means = np.array([np.mean(v) for v in full])
    within = np.mean([np.var(v, ddof=1) for v in full])
    sig = float(np.sqrt(max(np.var(means, ddof=1) - within / n, 0.0)))
    lever = np.mean([np.sqrt(r["fit"].across_inv[1, 1]) for r in rows])
    return float(np.degrees(sig * lever)), sig


def analyse(data, camera, gate_px=GATES[1]) -> dict:
    """Baseline value, the error budget from the photos, and the checks."""
    gated = strings.gate([d.trace for d in data], gate_px)
    planes = [d.plane for d in data if d.plane is not None]
    if planes:
        N = np.array([p.normal for p in planes])
        normal = N.mean(0)
        normal /= np.linalg.norm(normal)
        nerr = np.mean([p.normal_err for p in planes], 0)
    else:
        normal, nerr = None, None
    base = _angles(data, gated, camera, normal)
    S = _summary(base)
    terms = dict(photos=S["sem"], colour_channels=S["channel_sd"])
    terms["speckle"], sig_static = _static_texture(base)
    if normal is not None:  # perspective: the screen normal moved by its error, each axis
        sh = []
        for ax in (0, 1):
            vals = []
            for sgn in (1, -1):
                nn = normal.copy()
                nn[ax] += sgn * nerr[ax]
                nn /= np.linalg.norm(nn)
                vals.append(_summary(_angles(data, gated, camera, nn))["value"])
            sh.append((vals[0] - vals[1]) / 2)
        terms["perspective"] = float(np.hypot(*sh))
    else:
        terms["perspective"] = float("nan")
    lens = [_summary(_angles(data, gated, camera, normal, k_scale=1 + s * camera.k1_err))["value"] for s in (1, -1)]
    terms["lens"] = abs(lens[0] - lens[1]) / 2
    mod = [
        _summary(_angles(data, gated, camera, normal, max_order=15))["value"],
        _summary(_angles(data, gated, camera, normal, q_fixed=conical.Q_NOMINAL))["value"],
    ]
    terms["row_model"] = float(max(abs(m - S["value"]) for m in mod))
    gv = []
    for gw in GATES:
        gv.append(_summary(_angles(data, strings.gate([d.trace for d in data], gw), camera, normal))["value"])
    terms["string_tracer"] = float(np.ptp(gv) / 2)
    # include-everything variant of the row's outlier screen (spots > 6 x robust rms off the row): reported next to
    # the result and checked, not added to the budget (on 12-17 the screened spots are orders merged with the glare
    # and false detections past the row's end, which break the fit rather than measure an error)
    variants = {}
    if any((~d.row.good).any() for d in data):
        from dataclasses import replace

        allspots = [replace(d, row=replace(d.row, good=np.ones_like(d.row.good))) for d in data]
        try:
            variants["every spot kept (row screen off)"] = _summary(_angles(allspots, gated, camera, normal))["value"]
        except RuntimeError:
            variants["every spot kept (row screen off)"] = float("nan")
    tot = float(np.sqrt(np.nansum(np.array(list(terms.values())) ** 2)))
    chord = _summary(base, "vs_chord")
    fits = [r["fit"] for r in base]
    geo = dict(
        psi_deg=float(np.mean([f.psi_deg for f in fits])),
        psi_sd=float(np.std([f.psi_deg for f in fits], ddof=1)) if len(fits) > 1 else 0.0,
        along_rms_px=float(np.mean([f.rms_along for f in fits])),
        across_rms_px=float(np.mean([f.rms_across for f in fits])),
        string_offset_px=float(np.mean([np.mean([r["ch"][c]["offset_px"] for c in r["ch"]]) for r in base])),
        static_px=sig_static,
        camera_tilt_deg=list(planes[0].tilt_deg) if planes else None,
        q=float(np.mean([f.params[4] for f in fits])),
        R0_px=float(np.mean([f.params[1] for f in fits])),
    )
    checks = _checks(data, base, S, geo, planes)
    for name, v in variants.items():
        dv = v - S["value"]
        checks.append(
            (
                "ok" if abs(dv) < tot else "warn",
                f"{name}: {v:+.4f} deg ({dv:+.4f})"
                + (
                    ""
                    if abs(dv) < tot
                    else ": the screened spots matter; look at them (`spectrotation check` picture): orders merged "
                    "with the zero-order glare and detections past the row's end are expected; anything else is not"
                ),
            )
        )
    return dict(
        string_vs_wire_normal_deg=S["value"],
        error_deg=tot,
        terms_deg=terms,
        per_photo_deg=dict(zip([d.name for d in data], S["per_photo"])),
        channels_deg=S["channels"],
        vs_same_span_chord_deg=chord["value"],
        geometry=geo,
        checks=checks,
        variants_deg=variants,
        sign="counterclockwise from the wire normal to the string, as seen from the camera (facing the screen)",
        _base=base,
        _normal=normal,
    )


def _checks(data, base, S, geo, planes):
    """Plain-language quick-look checks: (level, message), level 'ok' / 'warn' / 'bad'."""
    out = []
    sat = np.mean([np.mean(d.row.sat[d.row.good] > 0) for d in data])
    out.append(
        (
            "ok" if sat < 0.3 else "warn",
            f"{100 * sat:.0f} % of the spots saturated" + ("" if sat < 0.3 else ": lower the exposure"),
        )
    )
    nsat = [d.row.glare_nsat for d in data]
    out.append(
        (
            "ok" if min(nsat) > 0 else "warn",
            "zero order (glare) found in every photo"
            if min(nsat) > 0
            else "no saturated glare in some photos: the zero order is the brightest point",
        )
    )
    off = abs(geo["string_offset_px"])
    lvl = "ok" if off >= 15 else ("warn" if off >= 8 else "bad")
    msg = {
        "ok": "",
        "warn": ": closer than 15 px pulls the spot centroids a little",
        "bad": ": on the spots; hang it about 20 px beside them",
    }[lvl]
    out.append((lvl, f"string {off:.0f} px from the row{msg}"))
    if len(data) > 1:
        ang = [np.degrees(np.arctan2(d.row.direction[1], d.row.direction[0])) for d in data]
        sd = float(np.std(ang, ddof=1))
        out.append(
            (
                "ok" if sd < 0.003 else "warn",
                f"row direction steady to {sd:.4f} deg between photos"
                + ("" if sd < 0.003 else ": did the camera or laser move?"),
            )
        )
        out.append(
            ("ok" if S["photo_sd"] < 0.01 else "warn", f"string angle scatter {S['photo_sd']:.4f} deg per photo")
        )
    if planes:
        t = max(abs(v) for v in planes[0].tilt_deg)
        out.append(
            (
                "ok" if t < 5 else "warn",
                "camera %.1f / %.1f deg off square to the screen" % tuple(planes[0].tilt_deg)
                + ("" if t < 5 else ": corrected, but square it up if you can"),
            )
        )
    else:
        out.append(("bad", "no rectangle marked: perspective not corrected (mark the printed square)"))
    out.append(
        (
            "ok",
            f"beam tilt psi {geo['psi_deg']:.3f} deg (row curvature); row model rms {geo['along_rms_px']:.1f} px along",
        )
    )
    off = [int(n_.split()[0]) for d in data for n_ in d.row.notes if "spots off the row" in n_]
    if off:
        out.append(
            (
                "ok" if max(off) <= 3 else "warn",
                f"{sum(off)} spots off the row in {len(off)} of {len(data)} photos (> 6 x robust rms), not used",
            )
        )
    for d in data:
        for n_ in d.row.notes:
            if "spots off the row" not in n_:
                out.append(("warn", f"{d.name}: {n_}"))
    return out


def analyse_row(data, camera) -> dict:
    """A burst with no string (row only: the checklist's string-removed frames, or a row check): per photo the
    wire-normal direction in the face-on view and the beam tilt psi, with the burst mean and its errors."""
    planes = [d.plane for d in data if d.plane is not None]
    normal = None
    if planes:
        normal = np.array([p.normal for p in planes]).mean(0)
        normal /= np.linalg.norm(normal)
    rows = _angles(data, [{} for _ in data], camera, normal)
    fits = [r["fit"] for r in rows]
    # wire normal direction: the row axis turned by the across slope b (face-on view, image x to the right, y down)
    ang = np.array([np.degrees(np.arctan2(f.e[1], f.e[0]) + np.arctan(f.across[1])) for f in fits])
    psi = np.array([f.psi_deg for f in fits])
    n = len(fits)
    speckle, sig_static = _static_texture(rows)
    sem = float(ang.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    out = dict(
        wire_normal_image_angle_deg=float(ang.mean()),
        error_deg=float(np.hypot(sem, speckle)),
        terms_deg=dict(photos=sem, speckle=speckle),
        per_photo_deg=dict(zip([d.name for d in data], ang.tolist())),
        psi_deg=float(psi.mean()),
        psi_err_deg=float(psi.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
        camera_tilt_deg=list(planes[0].tilt_deg) if planes else None,
        sign="image angle of the wire normal in the face-on view, from image x toward image y (y down); compare "
        "only within one camera pose (e.g. with the string vs with it removed)",
    )
    chk = []
    sat = np.mean([np.mean(d.row.sat[d.row.good] > 0) for d in data])
    chk.append(
        (
            "ok" if sat < 0.3 else "warn",
            f"{100 * sat:.0f} % of the spots saturated" + ("" if sat < 0.3 else ": lower the exposure"),
        )
    )
    sd = float(ang.std(ddof=1)) if n > 1 else 0.0
    chk.append(("ok" if sd < 0.003 else "warn", f"wire normal steady to {sd:.4f} deg between photos"))
    chk.append(("ok", f"beam tilt psi {out['psi_deg']:.3f} +- {out['psi_err_deg']:.3f} deg"))
    if not planes:
        chk.append(("warn", "no square marked: directions are in the tilted camera view"))
    out["checks"] = chk
    out["_base"] = rows
    return out


def measure_burst(paths, marks, camera, laser="green", log=print) -> tuple[dict, list]:
    """Everything for one burst. Returns (result dict, extracted photo data)."""
    marks = marks if isinstance(marks, Marks) else Marks.load(marks)
    camera = load_camera(camera)
    paths = [Path(p) for p in paths]
    log(f"{len(paths)} photos")
    data = extract(paths, marks, camera, laser, log)
    res = analyse(data, camera) if marks.string else analyse_row(data, camera)
    res["camera"] = dict(f_px=camera.f_px, k1=camera.k1, k2=camera.k2, name=camera.name)
    res["photos"] = [d.name for d in data]
    return res, data


def quick_check(photo, marks, camera, laser="green", overlay=None) -> list:
    """One photo, while setting up (no burst statistics): is the row found, are the spots saturated, how far is the
    string from the row, is the zero order in view, how far is the camera off square. Returns (level, message)
    pairs; with `overlay` a path, also saves a small picture of what was found."""
    marks = marks if isinstance(marks, Marks) else Marks.load(marks)
    camera = load_camera(camera) if not isinstance(camera, Camera) else camera
    ph = load(photo)
    rw = measure_row(ph, marks.zero_order, marks.row_point, laser)
    out = []
    n, sat = int(rw.good.sum()), float(np.mean(rw.sat[rw.good] > 0)) if rw.good.any() else 1.0
    out.append(
        (
            "ok" if n >= 15 else "bad",
            f"{n} spots on the row" + ("" if n >= 15 else ": is the laser on and the row point right?"),
        )
    )
    out.append(
        (
            "ok" if sat < 0.3 else "warn",
            f"{100 * sat:.0f} % of the spots saturated" + ("" if sat < 0.3 else ": lower the exposure"),
        )
    )
    out.append(
        (
            "ok" if rw.glare_nsat > 0 else "warn",
            "zero order (glare) in view"
            if rw.glare_nsat > 0
            else "no saturated zero order near the mark: is it in the frame?",
        )
    )
    s_pts = None
    if marks.string:
        spot_r = np.where(rw.sat[rw.good] > 0, 0.45, 0.32) * rw.spacing
        tr = strings.trace(ph, marks.string[0], marks.string[1], rw.xy[rw.good], spot_r=spot_r)
        g = tr.ch.get("G", {})
        nrm = np.array([-tr.d[1], tr.d[0]])
        if len(g.get("t", [])) >= 10:
            t, s = np.asarray(g["t"]), np.asarray(g["s"])
            c1, c0 = np.polyfit(t, s, 1)
            sp = (rw.xy[rw.good] - tr.c) @ np.c_[tr.d, nrm]
            inside = (sp[:, 0] > t.min()) & (sp[:, 0] < t.max())
            off = float(np.median(np.abs(sp[inside, 1] - (c0 + c1 * sp[inside, 0])))) if inside.any() else np.nan
            lvl = "ok" if off >= 15 else ("warn" if off >= 8 else "bad")
            out.append(
                (
                    lvl,
                    f"string {off:.0f} px from the spots"
                    + {"ok": "", "warn": ": move it to about 20 px", "bad": ": on the spots; move it to about 20 px"}[
                        lvl
                    ],
                )
            )
            s_pts = tr.c[None, :] + t[:, None] * tr.d + s[:, None] * nrm
        else:
            out.append(("bad", "string not found along the marked line: is it lit and in focus? (or re-mark it)"))
    if marks.rectangles:
        try:
            pl = rectify.plane_from_rectangles(ph, camera, marks.rectangles, marks.rectangle_tolerance_deg, n_mc=50)
            t_ = max(abs(v) for v in pl.tilt_deg)
            out.append(
                (
                    "ok" if t_ < 5 else "warn",
                    "camera %.1f / %.1f deg off square to the screen" % tuple(pl.tilt_deg)
                    + ("" if t_ < 5 else ": square it up if you can (it is corrected, but less is better)"),
                )
            )
        except Exception as e:  # noqa: BLE001
            out.append(("bad", f"square not measured ({e}): is it in view, and are the marked corners right?"))
    else:
        out.append(("warn", "no square marked: the camera tilt cannot be corrected"))
    if overlay:
        _overlay(ph, rw, s_pts, marks, overlay)
    return out


def _overlay(ph, rw, s_pts, marks, path):
    import matplotlib.pyplot as plt

    from . import style
    from .plots import save

    k = max(1, int(max(ph.rgb.shape[:2]) // 1500))
    img = np.clip(ph.rgb[::k, ::k] / 255.0, 0, 1)
    with style.context():
        fig, ax = plt.subplots(figsize=(6, 6 * img.shape[0] / img.shape[1]))
        ax.imshow(img)
        xy = rw.xy[rw.good] / k
        ax.plot(xy[:, 0], xy[:, 1], "o", mfc="none", mec="#3a9a3a", ms=6)
        xb = rw.xy[~rw.good] / k
        ax.plot(xb[:, 0], xb[:, 1], "x", color="#c23b22", ms=7, mew=1.5)
        if s_pts is not None:
            ax.plot(s_pts[:, 0] / k, s_pts[:, 1] / k, "-", color="#c23b22", lw=1)
        for r in marks.rectangles:
            q = np.vstack([r, r[:1]]) / k
            ax.plot(q[:, 0], q[:, 1], "-", color="#1b3a6b", lw=1)
        ax.set_axis_off()
        ax.set_title(
            f"{ph.name.replace('_', ' ')}: spots (green; screened out: red x), string (red), square (navy)", fontsize=9
        )
    save(fig, path)
