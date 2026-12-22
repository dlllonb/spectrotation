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
from .io import body_serial, load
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
    string_points: list = field(default_factory=list)  # fallback: points clicked along the string (no tracer)
    lit_photo: str = ""  # split burst: the lit photo the string and square were marked on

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


GLARE_MASK = 0.6  # mask radius around the zero-order glare, in spot spacings (its halo is wider than a spot's)


def _mask(rw):
    """Where the string tracer must not look: around each spot (saturated ones wider) and around the glare."""
    xy = np.vstack([rw.xy[rw.good], np.asarray(rw.glare, float)[None, :]])
    r = np.append(np.where(rw.sat[rw.good] > 0, 0.45, 0.32), GLARE_MASK) * rw.spacing
    return xy, r


def extract(paths, marks: Marks, camera: Camera, laser="green", log=print) -> list[PhotoData]:
    """The slow part: spots, glare, string chunks (and the rectangle edges) in every photo."""
    out = []
    for p in paths:
        ph = load(p)
        size = (ph.rgb.shape[1], ph.rgb.shape[0])
        rw = measure_row(ph, marks.zero_order, marks.row_point, laser)
        # mask around each spot along the string: saturated spots have wide halos (the 12-17 values)
        mxy, mr = _mask(rw)
        tr = strings.trace(ph, marks.string[0], marks.string[1], mxy, spot_r=mr) if marks.string else None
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


def extract_split(dark_paths, lit_paths, marks: Marks, camera: Camera, laser="green", log=print):
    """A split burst (the site checklist: dark frames for the spots, lit frames for the string and the square, from
    one tripod pose). Dark frames: the row only. Lit frames: the string, masked at the spots found in the dark frames,
    the square, and (if the laser is on and the spots show) the row again, for the pose check."""
    dark = []
    for p in dark_paths:
        ph = load(p)
        rw = measure_row(ph, marks.zero_order, marks.row_point, laser)
        log(f"  {ph.name} (dark): {int(rw.good.sum())} spots ({int((rw.sat > 0).sum())} saturated)")
        dark.append(PhotoData(ph.name, (ph.rgb.shape[1], ph.rgb.shape[0]), rw, None, None))
        del ph
    ref = max(dark, key=lambda d: int(d.row.good.sum())).row
    mask_xy, mask_r = _mask(ref)
    lit = []
    for p in lit_paths:
        ph = load(p)
        try:
            rw = measure_row(ph, marks.zero_order, marks.row_point, laser)
            if rw.good.sum() < 10:
                rw = None
        except RuntimeError:
            rw = None
        tr = strings.trace(ph, marks.string[0], marks.string[1], mask_xy, spot_r=mask_r) if marks.string else None
        pl = (
            rectify.plane_from_rectangles(ph, camera, marks.rectangles, marks.rectangle_tolerance_deg)
            if marks.rectangles
            else None
        )
        n_str = {c: len(tr.ch[c]["t"]) for c in "RGB"} if tr is not None else "none"
        log(f"  {ph.name} (lit): string chunks {n_str}; row {'seen' if rw is not None else 'not seen'}")
        lit.append(PhotoData(ph.name, (ph.rgb.shape[1], ph.rgb.shape[0]), rw, tr, pl))
        del ph
    return dark, lit


def _line_angles(rows) -> np.ndarray:
    """Row directions (deg), taken modulo 180 about the first one: a line has no sense, and atan2 jumps at +-180."""
    a = np.array([np.degrees(np.arctan2(r.direction[1], r.direction[0])) for r in rows])
    return (a - a[0] + 90.0) % 180.0 - 90.0 + a[0]


def _pose_check(dark, lit, value):
    """Did the camera move between the dark and the lit frames? The row's direction and the glare in the lit frames
    (laser on) against the dark frames. A turn of the camera about its axis adds to the string angle one for one."""
    seen = [d for d in lit if d.row is not None]
    if not seen:
        return [
            (
                "warn",
                "pose not checked: no row in the lit frames, so the pose term is unknown "
                "(keep the laser on while taking them)",
            )
        ], {}
    both = _line_angles([d.row for d in dark] + [d.row for d in seen])
    ad, al = both[: len(dark)], both[len(dark) :]
    sd_d = float(ad.std(ddof=1)) if len(ad) > 1 else 0.003
    sd_l = max(float(al.std(ddof=1)) if len(al) > 1 else sd_d, sd_d)
    err = float(np.hypot(sd_d / np.sqrt(len(ad)), sd_l / np.sqrt(len(al))))
    turn = float(al.mean() - ad.mean())
    shift = float(np.linalg.norm(np.mean([d.row.glare for d in seen], 0) - np.mean([d.row.glare for d in dark], 0)))
    lim = max(3 * err, 0.003)
    bad = abs(turn) > lim or shift > 1.5
    msg = f"camera pose, lit vs dark frames: turned {turn:+.4f} +- {err:.4f} deg, glare moved {shift:.1f} px" + (
        ": the camera moved between them; retake both sets without touching it (if you cannot: the result "
        f"corrected for the measured turn would be {value + turn:+.4f} deg, a fallback only)"
        if bad
        else ""
    )
    # sign: a turn of the camera between the sets adds to the string angle one for one, with the opposite sign
    return [("bad" if bad else "ok", msg)], dict(
        turn_deg=turn,
        turn_err_deg=err,
        lit_sem_deg=float(sd_l / np.sqrt(len(al))),
        glare_shift_px=shift,
        corrected_deg=value + turn,
    )


def _angles(data, gated, camera, normal, k_scale=1.0, max_order=None, q_fixed=None, lit=None, p_start=None):
    """Per photo: {channel: string vs wire normal (deg)} plus the row fit; in the face-on view for `normal`.
    Split burst (`lit`: the frames the strings in `gated` come from): every row fit is paired with every lit frame's
    string; rec['ch'] then holds the mean over the lit frames and rec['pairs'] the value per lit frame."""
    R = rectify.rotation_to_face(normal) if normal is not None else np.eye(3)
    faced = []
    for d in data:
        to_face = lambda uv, d=d: rectify.face_on(camera.undistort(uv, d.size, k_scale), R, camera.f_px)  # noqa: E731
        faced.append((to_face, to_face(d.row.xy[d.row.good]), to_face(d.row.glare)[0]))
    # pass 1: each photo on its own; the burst's median geometry then numbers the orders in every photo the same way
    # (given: the baseline's, reused by the budget's variants)
    if p_start is None:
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
    if lit is not None:
        lit_face = [
            lambda uv, d=d: rectify.face_on(camera.undistort(uv, d.size, k_scale), R, camera.f_px)  # noqa: E731
            for d in lit
        ]
        chans = [c for c in "RGB" if all(c in g for g in gated)]
        if not chans:
            raise RuntimeError("no colour channel of the string was traced in every lit frame")
        for _, P, g0 in faced:
            fit = conical.fit_row(P, g0, q_fixed, max_order, p_start=p_start)
            rec = dict(fit=fit, ch={}, pairs={}, p_start=p_start)
            for chn in chans:
                per = [conical.string_angle(fit, lf(g[chn])) for lf, g in zip(lit_face, gated)]
                rec["pairs"][chn] = [p["vs_wire_normal"] for p in per]
                rec["ch"][chn] = dict(
                    vs_wire_normal=float(np.mean([p["vs_wire_normal"] for p in per])),
                    vs_chord=float(np.mean([p["vs_chord"] for p in per])),
                    offset_px=float(np.mean([p["offset_px"] for p in per])),
                    span_px=per[0]["span_px"],
                )
                rec.setdefault("string_face", {})[chn] = lit_face[0](gated[0][chn])
            rows.append(rec)
        return rows
    for (to_face, P, g0), g in zip(faced, gated):
        fit = conical.fit_row(P, g0, q_fixed, max_order, p_start=p_start)
        rec = dict(fit=fit, ch={}, p_start=p_start)
        for chn in "RGB":
            if chn in g:
                xy = to_face(g[chn])
                rec["ch"][chn] = conical.string_angle(fit, xy)
                rec.setdefault("string_face", {})[chn] = xy
        rows.append(rec)
    return rows


def _used(rows):
    """The photos whose string was traced, and the colour channels traced in all of them. A photo where the string
    was not found (someone in front, the tracer lost it) is left out and reported, not allowed to spoil the burst."""
    idx = [i for i, r in enumerate(rows) if r["ch"]]
    if not idx:
        raise RuntimeError("the string was not traced in any photo")
    chans = [c for c in "RGB" if all(c in rows[i]["ch"] for i in idx)]
    if not chans:  # keep the photos with the most common channel
        best = max("RGB", key=lambda c: sum(c in rows[i]["ch"] for i in idx))
        idx = [i for i in idx if best in rows[i]["ch"]]
        chans = [c for c in "RGB" if all(c in rows[i]["ch"] for i in idx)]
    return idx, chans


def _summary(rows, key="vs_wire_normal"):
    idx, chans = _used(rows)
    M = np.array([[rows[i]["ch"][c][key] for c in chans] for i in idx])
    per_photo = M.mean(1)
    return dict(
        used=idx,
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


def _clicked_error_deg(pts):
    """Slope error (deg) of a straight line through points clicked by hand, from their scatter about it."""
    pts = np.asarray(pts, float)
    c = pts.mean(0)
    _, sv, vt = np.linalg.svd(pts - c)
    t = (pts - c) @ vt[0]
    r = (pts - c) @ vt[1]
    sig = np.sqrt((r**2).sum() / max(len(pts) - 2, 1))
    return float(np.degrees(sig / np.sqrt(((t - t.mean()) ** 2).sum())))


def _rescreen(rw, k):
    """The row's outlier screen (row.measure_row) at k x the robust rms instead of 6: spots off a weighted
    quadratic along the row."""
    d = rw.direction / np.linalg.norm(rw.direction)
    t = (rw.xy - rw.glare) @ d
    s = (rw.xy - rw.glare) @ np.array([-d[1], d[0]])
    q = np.polynomial.polynomial.polyfit(t / 1000.0, s, 2, w=np.sqrt(rw.flux))
    r = s - np.polynomial.polynomial.polyval(t / 1000.0, q)
    rr = 1.4826 * np.median(np.abs(r - np.median(r)))
    return np.abs(r) < max(k * rr, 1.0)


def analyse(data, camera, gate_px=GATES[1], lit=None, clicked=None, planes=None) -> dict:
    """Baseline value, the error budget from the photos, and the checks. `lit`: the lit frames of a split burst
    (`data` then holds the dark frames, for the row only). `clicked`: points clicked along the string, used in
    place of the tracer (a coarse fallback). `planes`: the square measured in other frames (lit, same pose)."""
    sfr = lit if lit is not None else data  # the frames with the string and the square
    if clicked is not None:
        gated = [{"G": np.asarray(clicked, float)} for _ in sfr]
    else:
        gated = strings.gate([d.trace for d in sfr], gate_px)
        if not any(k in g for g in gated for k in "RGB"):
            nsat = np.mean([np.mean(d.row.sat[d.row.good] > 0) for d in data if d.row is not None])
            raise RuntimeError(
                "the string was not found in any photo"
                + (
                    f": {100 * nsat:.0f} % of the spots are saturated, and their masks hide the string; lower the "
                    "exposure (or hang the string further from the row)"
                    if nsat > 0.8
                    else ": is it lit and in focus, and are the marked string points on it? (`check` shows it)"
                )
            )
    planes = planes or [d.plane for d in sfr if d.plane is not None]
    if planes:
        N = np.array([p.normal for p in planes])
        normal = N.mean(0)
        normal /= np.linalg.norm(normal)
        nerr = np.mean([p.normal_err for p in planes], 0)
    else:
        normal, nerr = None, None
    base = _angles(data, gated, camera, normal, lit=lit)
    ps = base[0]["p_start"]
    S = _summary(base)
    terms = dict(photos=S["sem"], colour_channels=S["channel_sd"])
    split = None
    if lit is not None:  # rows and strings from different frames: each one's photo-to-photo scatter, then together
        M = np.array([[np.mean([r["pairs"][c][j] for c in r["pairs"]]) for j in range(len(lit))] for r in base])
        per_lit = M.mean(0)
        s_sem = float(per_lit.std(ddof=1) / np.sqrt(len(per_lit))) if len(per_lit) > 1 else float("nan")
        terms["photos"] = float(np.hypot(S["sem"], s_sem))
        split = dict(
            row_sem=S["sem"],
            string_sem=s_sem,
            per_lit_photo=dict(zip([d.name for d in lit], per_lit.tolist())),
            string_photo_sd=float(per_lit.std(ddof=1)) if len(per_lit) > 1 else float("nan"),
        )
    terms["speckle"], sig_static = _static_texture(base)
    if normal is not None:  # perspective: the screen normal moved by its error, each axis
        sh = []
        for ax in (0, 1):
            vals = []
            for sgn in (1, -1):
                nn = normal.copy()
                nn[ax] += sgn * nerr[ax]
                nn /= np.linalg.norm(nn)
                vals.append(_summary(_angles(data, gated, camera, nn, lit=lit, p_start=ps))["value"])
            sh.append((vals[0] - vals[1]) / 2)
        terms["perspective"] = float(np.hypot(*sh))
    else:
        terms["perspective"] = float("nan")

    def normal_k(ks):  # the square refitted with the same lens change
        if normal is None or not planes:
            return normal
        nk = np.mean([rectify.normal_with_lens(p, camera, ks) for p in planes], 0)
        return nk / np.linalg.norm(nk)

    lens = [
        _summary(
            _angles(
                data, gated, camera, normal_k(1 + s * camera.k1_err), k_scale=1 + s * camera.k1_err, lit=lit, p_start=ps
            )
        )["value"]
        for s in (1, -1)
    ]
    terms["lens"] = abs(lens[0] - lens[1]) / 2
    # row model: the orders beyond 15 left out, and one q (lambda / period) for the whole burst instead of a free q in
    # each photo (the burst's mean q: the laser and the grid set it, and it does not change between frames)
    q_burst = float(np.mean([r["fit"].params[4] for r in base]))
    mod = [
        _summary(_angles(data, gated, camera, normal, max_order=15, lit=lit, p_start=ps))["value"],
        _summary(_angles(data, gated, camera, normal, q_fixed=q_burst, lit=lit, p_start=ps))["value"],
    ]
    terms["row_model"] = float(max(abs(m - S["value"]) for m in mod))
    gv = []
    for gw in GATES if clicked is None else ():
        gv.append(
            _summary(_angles(data, strings.gate([d.trace for d in sfr], gw), camera, normal, lit=lit, p_start=ps))[
                "value"
            ]
        )
    if clicked is None:
        terms["string_tracer"] = float(np.ptp(gv) / 2)
    else:
        terms["string clicked by hand (coarse)"] = _clicked_error_deg(clicked)
    # the row's outlier screen (spots > 6 x robust rms off the row): its threshold is a choice, so 4x and 10x give a
    # budget term (half the spread); the include-everything variant (screen off) is reported and checked, not added
    # to the budget (on 12-17 the screened spots are orders merged with the glare and false detections past the
    # row's end, which break the fit rather than measure an error: 50b +0.061 +- 0.109)
    from dataclasses import replace

    variants, screen = {}, [S["value"]]
    if any((~d.row.good).any() for d in data):
        for k in (4.0, 10.0):
            dk = [replace(d, row=replace(d.row, good=_rescreen(d.row, k))) for d in data]
            try:
                screen.append(_summary(_angles(dk, gated, camera, normal, lit=lit, p_start=ps))["value"])
            except RuntimeError:
                pass
        allspots = [replace(d, row=replace(d.row, good=np.ones_like(d.row.good))) for d in data]
        try:
            variants["every spot kept (row screen off)"] = _summary(
                _angles(allspots, gated, camera, normal, lit=lit, p_start=ps)
            )["value"]
        except RuntimeError:
            variants["every spot kept (row screen off)"] = float("nan")
    terms["row_screen"] = float(np.ptp(screen) / 2)
    pc = []
    if split is not None:  # a turn of the camera between the dark and lit frames enters one for one. The term: how well
        # the lit frames fix the pose (their row's sem; the dark rows' sem is in the photos term already) and any
        # turn beyond the noise (a turn too large is flagged bad by the check)
        pc, split["pose"] = _pose_check(data, lit, S["value"])
        pose = split["pose"]
        terms["camera pose, dark vs lit frames"] = (
            float(np.sqrt(max(pose["turn_deg"] ** 2 - pose["turn_err_deg"] ** 2, 0.0) + pose["lit_sem_deg"] ** 2))
            if pose
            else float("nan")
        )
    tot = float(np.sqrt(np.nansum(np.array(list(terms.values())) ** 2)))
    chord = _summary(base, "vs_chord")
    fits = [r["fit"] for r in base]
    off = float(np.mean([np.mean([r["ch"][c]["offset_px"] for c in r["ch"]]) for r in base if r["ch"]]))
    nn = np.mean([f.n for f in fits], 0)
    geo = dict(
        psi_deg=float(np.mean([f.psi_deg for f in fits])),
        psi_sd=float(np.std([f.psi_deg for f in fits], ddof=1)) if len(fits) > 1 else 0.0,
        along_rms_px=float(np.mean([f.rms_along for f in fits])),
        across_rms_px=float(np.mean([f.rms_across for f in fits])),
        string_offset_px=off,
        # which side of the row the string is on as seen in the upright photo (+1: right of a vertical row, below a
        # horizontal one), independent of the fit's own sign choice; combine uses it for the perspective term
        string_side=int(np.sign(off * nn[np.argmax(np.abs(nn))])) if np.isfinite(off) else 0,
        glare_px=np.mean([d.row.glare for d in data], 0).round(1).tolist(),
        static_px=sig_static,
        camera_tilt_deg=list(planes[0].tilt_deg) if planes else None,
        q=float(np.mean([f.params[4] for f in fits])),
        R0_px=float(np.mean([f.params[1] for f in fits])),
    )
    checks = _checks(data, base, S if split is None else dict(S, photo_sd=split["string_photo_sd"]), geo, planes)
    if camera.k1 == 0 and camera.k2 == 0:
        checks.append(
            (
                "warn",
                "the camera has no lens distortion set, so the lens term is 0: use a preset (--camera) or measure the "
                "lens once with `spectrotation lens`",
            )
        )
    if split is not None:
        checks = pc + checks
        if len(lit) < 3:
            checks.append(
                (
                    "warn",
                    f"string error from only {len(lit)} lit frames (its scatter is poorly known): take 5 or more",
                )
            )
    unknown = [k for k, v in terms.items() if not np.isfinite(v)]
    if unknown:
        checks.append(
            (
                "bad",
                f"error incomplete: {', '.join(unknown)} unknown, so the error ({tot:.4f} deg) leaves them out",
            )
        )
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
        error_unknown_terms=unknown,
        terms_deg=terms,
        per_photo_deg=(
            dict(zip([data[i].name for i in S["used"]], S["per_photo"])) if split is None else split["per_lit_photo"]
        ),
        channels_deg=S["channels"],
        vs_same_span_chord_deg=chord["value"],
        geometry=geo,
        checks=checks,
        variants_deg=variants,
        split=split,
        sign="counterclockwise from the wire normal to the string, as seen from the camera (facing the screen)",
        _base=base,
        _normal=normal,
    )


def _row_model_check(rms_along):
    """The conical row model along the row: a few px rms when the orders are numbered right; much more means a
    misnumbered side (a glare halo's false or pulled spots near the zero order) or too few spots."""
    m = float(np.median(rms_along))
    lvl = "ok" if m < 3 else ("warn" if m < 5 else "bad")
    return (
        lvl,
        f"row model fits to {m:.1f} px rms along the row"
        + {
            "ok": "",
            "warn": ": look at the check picture for false spots near the zero order",
            "bad": ": the orders are probably misnumbered or too few; this burst cannot be used as it is",
        }[lvl],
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
    n_used, n_all = len(S["used"]), len(base)
    if n_used < n_all:
        out.append(
            (
                "warn" if n_used >= 3 else "bad",
                f"string traced in {n_used} of {n_all} photos (the others are left out)"
                + ("" if n_used >= 3 else ": too few to measure the photo scatter; retake, or see the check picture"),
            )
        )
    if len(data) > 1:
        sd = float(np.std(_line_angles([d.row for d in data]), ddof=1))
        out.append(
            (
                "ok" if sd < 0.003 else "warn",
                f"row direction steady to {sd:.4f} deg between photos"
                + ("" if sd < 0.003 else ": did the camera or laser move?"),
            )
        )
        if np.isfinite(S["photo_sd"]):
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
    out.append(("ok", f"beam tilt psi {geo['psi_deg']:.3f} deg (row curvature)"))
    out.append(_row_model_check([r["fit"].rms_along for r in base]))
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


def analyse_row(data, camera, normal=None, planes=None) -> dict:
    """A burst with no string (row only: the checklist's string-removed frames, or a row check): per photo the
    wire-normal direction in the face-on view and the beam tilt psi, with the burst mean and its errors."""
    planes = planes or [d.plane for d in data if d.plane is not None]
    if normal is None and planes:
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
    chk.append(
        (
            "ok" if sd < 0.003 else ("warn" if sd < 0.05 else "bad"),
            f"wire normal steady to {sd:.4f} deg between photos"
            + ("" if sd < 0.05 else ": the row fit is not reliable (see the row model line)"),
        )
    )
    chk.append(_row_model_check([f.rms_along for f in fits]))
    pe = out["psi_err_deg"]
    chk.append(
        (
            "ok" if pe < 0.1 else ("warn" if pe < 1.0 else "bad"),
            f"beam tilt psi {out['psi_deg']:.3f} +- {pe:.3f} deg" + ("" if pe < 0.1 else ": poorly measured"),
        )
    )
    if not planes:
        chk.append(("warn", "no square marked: directions are in the tilted camera view"))
    out["checks"] = chk
    out["_base"] = rows
    return out


def typed_plane(tilt_deg, err_deg) -> rectify.Plane:
    """Fallback when no square is in view: the camera's tilt off square typed in (the two angles `spectrotation
    check` prints, from an earlier photo of this pose or measured otherwise), with its error."""
    a, b = np.radians(tilt_deg)
    n = np.array([np.tan(a), np.tan(b), -1.0])
    n /= np.linalg.norm(n)
    e = np.radians(err_deg)
    return rectify.Plane(normal=n, normal_err=np.array([e, e]), tilt_deg=tuple(tilt_deg), notes=["typed by hand"])


def _fallbacks(res, clicked, typed):
    if typed is not None:
        res["terms_deg"]["perspective (typed tilt)"] = res["terms_deg"].pop("perspective")
        res["checks"].insert(
            0, ("warn", "camera tilt typed by hand (%.1f / %.1f deg): its error is the typed one" % typed.tilt_deg)
        )
    if clicked is not None:
        res["checks"].insert(
            0, ("warn", f"string clicked by hand ({len(clicked)} points), not traced: a coarse fallback")
        )
    res["fallbacks"] = dict(
        string_clicked=clicked is not None, tilt_typed=list(typed.tilt_deg) if typed is not None else None
    )
    return res


def string_pull(rows_with, rows_without, camera, normal) -> tuple:
    """The checklist's string-removed frames: the wire normal's direction with the string on the screen vs with it
    removed (same camera pose, same face-on view). A string that pulls the spot centroids turns the row."""
    a = analyse_row(rows_with, camera, normal)
    b = analyse_row(rows_without, camera, normal)
    d = a["wire_normal_image_angle_deg"] - b["wire_normal_image_angle_deg"]
    e = float(np.hypot(a["terms_deg"]["photos"], b["terms_deg"]["photos"]))  # speckle is common to both: left out
    lvl = "ok" if abs(d) < max(3 * e, 0.001) else "warn"
    msg = f"row with the string vs without it: {d:+.4f} +- {e:.4f} deg" + (
        "" if lvl == "ok" else ": the string pulls the spots; hang it further from the row"
    )
    return (lvl, msg), dict(difference_deg=d, error_deg=e, without_photos=[x.name for x in rows_without])


def square_planes(paths, marks: Marks, camera: Camera, log=print) -> list:
    """The square alone, from frames taken with the lights on at the same pose (`string --square-photos`)."""
    out = []
    for p in paths:
        ph = load(p)
        pl = rectify.plane_from_rectangles(ph, camera, marks.rectangles, marks.rectangle_tolerance_deg)
        log(f"  {ph.name} (square): camera tilt {pl.tilt_deg[0]:+.1f} / {pl.tilt_deg[1]:+.1f} deg")
        out.append(pl)
        del ph
    return out


def measure_burst(
    paths, marks, camera, laser="green", log=print, row_paths=None, tilt=None, nostring_paths=None, square_paths=None
) -> tuple[dict, list]:
    """Everything for one burst. Returns (result dict, extracted photo data). `row_paths`: a split burst, with the
    row from these (dark) frames and the string and the square from `paths` (the lit frames). `tilt`: fallback
    ((tilt_x_deg, tilt_y_deg), err_deg) when no square is in view. Marks with `string_points` and no `string`: the
    clicked points stand in for the tracer. `square_paths`: frames (lights on, same pose) used only for the square,
    when the row and the string share the dark frames but the square does not show in them."""
    marks = marks if isinstance(marks, Marks) else Marks.load(marks)
    camera = load_camera(camera)
    paths = [Path(p) for p in paths]
    clicked = marks.string_points if (marks.string_points and not marks.string) else None
    typed = typed_plane(*tilt) if tilt is not None else None
    if typed is not None and marks.rectangles:
        log("  a square is marked but the typed tilt is used, as asked")
        marks = Marks(**{**marks.__dict__, "rectangles": []})
    if row_paths:
        if square_paths:
            log("  --square-photos ignored: in a split burst the lit frames give the square")
        row_paths = [Path(p) for p in row_paths]
        log(f"{len(row_paths)} dark frames (row), {len(paths)} lit frames (string, square)")
        dark, lit = extract_split(row_paths, paths, marks, camera, laser, log)
        for d in lit:
            d.plane = typed or d.plane
        res = _fallbacks(analyse(dark, camera, lit=lit, clicked=clicked), clicked, typed)
        res["photos"] = [d.name for d in dark]  # the row frames (the figure's left panel shows one of them)
        res["lit_photos"] = [d.name for d in lit]
        res["mode"] = "split: row from dark frames, string and square from lit frames"
        res["camera"] = dict(f_px=camera.f_px, k1=camera.k1, k2=camera.k2, name=camera.name, body=body_serial(paths[0]))
        _nostring(res, dark, nostring_paths, marks, camera, laser, log)
        return res, (dark, lit)
    log(f"{len(paths)} photos")
    sq = None
    if square_paths and typed is None:
        if not marks.rectangles:
            raise ValueError("--square-photos needs the square's corners in the marks")
        sq = square_planes([Path(p) for p in square_paths], marks, camera, log)
        marks = Marks(**{**marks.__dict__, "rectangles": []})  # not looked for in the dark frames
    data = extract(paths, marks, camera, laser, log)
    for d in data:
        d.plane = typed or d.plane
    if marks.string or clicked is not None:
        res = _fallbacks(analyse(data, camera, clicked=clicked, planes=sq), clicked, typed)
    else:
        res = analyse_row(data, camera, planes=sq)
    if sq:
        res["square_photos"] = [Path(p).name for p in square_paths]
    res["camera"] = dict(f_px=camera.f_px, k1=camera.k1, k2=camera.k2, name=camera.name, body=body_serial(paths[0]))
    res["photos"] = [d.name for d in data]
    res["mode"] = "same photos: row and string in every photo" if "split" in res else "row only"
    if "split" in res:
        _nostring(res, data, nostring_paths, marks, camera, laser, log)
    return res, data


def _nostring(res, rows_with, nostring_paths, marks, camera, laser, log):
    if not nostring_paths:
        return
    log(f"{len(nostring_paths)} frames with the string removed")
    bare = Marks(**{**marks.__dict__, "string": [], "string_points": [], "rectangles": []})
    without = extract([Path(p) for p in nostring_paths], bare, camera, laser, log)
    chk, res["string_pull"] = string_pull(rows_with, without, camera, res["_normal"])
    res["checks"].append(chk)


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
        mxy, mr = _mask(rw)
        tr = strings.trace(ph, marks.string[0], marks.string[1], mxy, spot_r=mr)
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
