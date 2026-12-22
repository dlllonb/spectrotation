"""Command-line steps of the site method (registered in __main__.py)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

# Terms the photos and FARO points of one hang cannot measure: the site plan's values (deg). Override with
# --estimates file.json ({"name": value, ...}); a measured value replaces an estimate.
ESTIMATES_GRAVITY = {
    "string sag": 0.0015,
    "FARO level": 0.0010,
    "drift": 0.0010,
    "screen flatness": 0.0008,
    "beam vs rotation axis": 0.0006,
    "string standoff": 0.0005,
}
ESTIMATES_SMR = {k: v for k, v in ESTIMATES_GRAVITY.items() if k != "FARO level"} | {"SMR seating": 0.0017}


def _dump(obj, path):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return str(o)

    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=conv)


def cmd_mark(a):
    from .marks import mark

    m = mark(a.photo, a.output, lit_path=a.lit, string_points=a.string_points)
    print(f"wrote {a.output}: zero order {m.zero_order}, {len(m.rectangles)} rectangle(s)")


def cmd_check(a):
    from .burst import quick_check

    res = quick_check(a.photo, a.marks, a.camera, a.laser, overlay=a.output)
    for lvl, msg in res:
        print(f"  [{lvl:4s}] {msg}")
    worst = "bad" if any(r[0] == "bad" for r in res) else ("warn" if any(r[0] == "warn" for r in res) else "ok")
    print(
        {
            "ok": "ready: take the burst",
            "warn": "usable; fix the warnings if you can",
            "bad": "fix the 'bad' lines before taking the burst",
        }[worst]
        + f"  (picture: {a.output})"
    )


def cmd_string(a):
    from . import site_plots
    from .burst import measure_burst
    from .plots import save

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    tilt = (tuple(a.tilt_deg), a.tilt_err) if a.tilt_deg else None
    res, _ = measure_burst(
        a.photos,
        a.marks,
        a.camera,
        laser=a.laser,
        row_paths=a.row_photos,
        tilt=tilt,
        nostring_paths=a.no_string_photos,
        square_paths=a.square_photos,
    )
    print()
    for lvl, msg in res["checks"]:
        print(f"  [{lvl:4s}] {msg}")
    if "string_vs_wire_normal_deg" not in res:  # row only
        print(
            f"\nrow only: wire normal at image angle {res['wire_normal_image_angle_deg']:+.4f} +- "
            f"{res['error_deg']:.4f} deg (face-on view); psi {res['psi_deg']:.3f} +- {res['psi_err_deg']:.3f} deg"
        )
        _dump({k: v for k, v in res.items() if not k.startswith("_")}, out / "results.json")
        print(f"wrote {out}")
        return
    print(
        f"\nstring vs wire normal: {res['string_vs_wire_normal_deg']:+.4f} +- {res['error_deg']:.4f} deg "
        f"({len(res['photos'])} photos; + = counterclockwise as seen from the camera)"
    )
    save(site_plots.string_figure(res), out / "string_vs_wire_normal.png")
    save(
        site_plots.budget_figure(res["terms_deg"], res["error_deg"], "String vs wire normal: error terms", None),
        out / "string_budget.png",
    )
    _dump({k: v for k, v in res.items() if not k.startswith("_")}, out / "results.json")
    print(f"wrote {out}")


# Photo terms that are the same for every hang taken with one camera and one row (combine does not average them down):
# the lens, the row model and the row screen. The perspective term averages down only when the string is hung on both
# sides of the row (its first order then cancels); otherwise it is common too.
COMMON_PHOTO_TERMS = ("lens", "row_model", "row_screen")


def _photo_split(terms: dict) -> dict:
    """The burst's error terms (deg) in three parts: independent from hang to hang, perspective, common."""
    q = lambda ks: float(np.sqrt(sum(terms[k] ** 2 for k in ks if np.isfinite(terms[k]))))  # noqa: E731
    persp = [k for k in terms if k.startswith("perspective")]
    common = [k for k in terms if k in COMMON_PHOTO_TERMS]
    rest = [k for k in terms if k not in persp + common]
    return dict(independent=q(rest), perspective=q(persp), common=q(common))


def _est(path, base):
    est = dict(base)
    if path:
        est.update(json.load(open(path)))
    return est


def cmd_wires(a):
    from . import faro, site_plots
    from .plots import save

    pts = faro.read_points(a.faro)
    need = list(a.string) + list(a.smrs) + list(a.screen or []) + ([a.beam_spot] if a.beam_spot else [])
    missing = [n for n in need if n not in pts]
    if missing:
        raise SystemExit(f"not in {a.faro}: {missing}; names there: {sorted(pts)[:30]}")
    ph = json.load(open(a.photos))
    ends = [pts[n].xyz for n in a.string]
    screen = ends + [pts[n].xyz for n in (a.screen or [])]
    if len(screen) < 3:
        raise SystemExit("the screen plane needs at least one --screen point besides the string ends")
    smr = [pts[n].xyz for n in a.smrs]
    if ph.get("error_unknown_terms"):
        print(f"  [bad ] the photos' error leaves out unknown terms: {', '.join(ph['error_unknown_terms'])}")
    w = faro.wires_with_errors(ends, screen, smr, ph["string_vs_wire_normal_deg"], ph["error_deg"], a.point_err_mm)
    tilt = faro.string_vs_vertical(ends[0], ends[1])
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    split = _photo_split(ph["terms_deg"])
    off = ph.get("geometry", {}).get("string_offset_px")
    summary = dict(
        wires=w,
        string=tilt,
        photos=a.photos,
        faro=Path(a.faro).name,
        string_ends_mm=[list(e) for e in ends],
        smr_mm=[list(p) for p in smr],
        string_side=int(np.sign(off)) if off is not None and np.isfinite(off) else 0,
    )
    for key in ("theta_gravity_deg", "theta_smr_deg"):  # the photo error in parts, scaled from delta to this angle
        r = w["errors_deg"][key]["photos"] / ph["error_deg"] if ph["error_deg"] > 0 else 1.0
        w["errors_deg"][key]["photos_parts"] = {k: r * v for k, v in split.items()}
    for key, label, est0 in (
        ("theta_gravity_deg", "Wires vs gravity", ESTIMATES_GRAVITY),
        ("theta_smr_deg", "Wires vs SMRs", ESTIMATES_SMR),
    ):
        terms = {
            "photos (string vs wire normal)": w["errors_deg"][key]["photos"],
            "FARO points": w["errors_deg"][key]["faro_points"],
        }
        est = _est(a.estimates, est0)
        terms.update({f"{k} (estimate)": v for k, v in est.items()})
        tot = float(np.sqrt(sum(v**2 for v in terms.values())))
        summary[key.replace("_deg", "_budget")] = dict(terms=terms, total=tot)
        print(f"{label}: {w[key]:+.4f} +- {tot:.4f} deg")
        save(site_plots.budget_figure(terms, tot, f"{label}: error terms"), out / f"budget_{key[6:-4]}.png")
    print(f"string tilt from vertical {tilt['tilt_deg']:.4f} deg; signs: + = counterclockwise looking along the beam")
    if a.beam_spot:
        spot = np.asarray(pts[a.beam_spot].xyz, float)
        e0, e1 = np.asarray(ends[0], float), np.asarray(ends[1], float)
        r1, r2, ln = np.linalg.norm(e0 - spot), np.linalg.norm(e1 - spot), np.linalg.norm(e1 - e0)
        psi = ph.get("geometry", {}).get("psi_deg", float("nan"))
        bias = float(np.degrees(np.arcsin(np.sin(np.radians(psi)) * (r2 - r1) / ln)))
        per_m = abs(r2 - r1) / (ln / 1000)
        summary["beam_spot_check"] = dict(
            r1_mm=r1, r2_mm=r2, length_mm=ln, mm_per_m=per_m, psi_deg=psi, chord_bias_size_deg=abs(bias)
        )
        print(
            f"  [{'ok  ' if per_m < 5 else 'warn'}] "
            f"string ends {r1:.0f} and {r2:.0f} mm from the beam spot ({per_m:.1f} mm per m of string; aim "
            f"below 5): a straight chord would be off the wire normal by {abs(bias):.4f} deg at psi {psi:.3f}. "
            "Not applied: the straightened row needs no correction; this checks the hang."
        )
    _dump(summary, out / "wires.json")
    print(f"wrote {out}")


def combine(files, key="theta_gravity_deg"):
    """Several hangings (and cameras) of the string: one value, the scatter tests, and the total error.

    Files that share the FARO string end points (two cameras on one hang) are one hang: their photo values are
    averaged first, their FARO string-and-screen error is counted once, and the cameras are compared with each other on
    their photo errors (the camera test). The hangs are then averaged with the errors that change from hang to hang.
    Errors that do not are added once, at the end, not averaged down:
    - the photo terms that stay with the camera and the row (lens, row model, row screen);
    - the perspective term, unless the string was hung on both sides of the row (its first order then cancels);
    - the FARO SMR points, when every hang uses the same SMR points;
    - the site-plan estimates.
    When the hangs (or the cameras) scatter more than their errors (chi2/ndf > 1), the error of the mean is scaled up
    by sqrt(chi2/ndf), never down."""
    rows = []
    for f in files:
        w = json.load(open(f))
        e = w["wires"]["errors_deg"][key]
        ends = w.get("string_ends_mm")
        hang = json.dumps(np.round(np.asarray(ends, float), 3).tolist()) if ends is not None else str(f)
        parts = e.get("photos_parts", dict(independent=e["photos"], perspective=0.0, common=0.0))
        rows.append(
            dict(
                file=str(f),
                hang=hang,
                value=w["wires"][key],
                ind=parts["independent"],
                persp=parts["perspective"],
                com=parts["common"],
                faro_ss=e.get("faro_string_screen", e["faro_points"]),
                faro_smr=e.get("faro_smr", 0.0),
                smr=json.dumps(np.round(np.asarray(w.get("smr_mm", []), float), 3).tolist()),
                side=w.get("string_side", 0),
            )
        )
    both_sides = {1, -1} <= {r["side"] for r in rows}
    same_smr = len({r["smr"] for r in rows}) == 1 and len(rows) > 1
    hangs, cam_chi2, cam_ndf = [], 0.0, 0
    for h in dict.fromkeys(r["hang"] for r in rows):
        g = [r for r in rows if r["hang"] == h]
        e_cam = np.array([np.hypot(r["ind"], r["persp"]) for r in g])  # cameras differ in their lens view too
        wp = 1 / e_cam**2
        vals = np.array([r["value"] for r in g])
        m = float(np.sum(wp * vals) / wp.sum())
        cam_chi2 += float(np.sum(wp * (vals - m) ** 2))
        cam_ndf += len(g) - 1
        col = {k: np.array([r[k] for r in g]) for k in ("ind", "persp", "com", "faro_ss", "faro_smr")}
        hh = {k: float(np.sqrt(np.sum((wp * col[k]) ** 2)) / wp.sum()) for k in ("ind", "persp")}  # independent
        hh |= {k: float(np.sum(wp * col[k]) / wp.sum()) for k in ("com", "faro_ss", "faro_smr")}  # shared
        own = (
            [hh["ind"], hh["faro_ss"]] + ([hh["persp"]] if both_sides else []) + ([] if same_smr else [hh["faro_smr"]])
        )
        hangs.append(
            dict(
                files=[r["file"] for r in g],
                value_deg=m,
                error_deg=float(np.sqrt(np.sum(np.square(own)))),
                cameras=len(g),
            )
            | hh
        )
    v = np.array([h["value_deg"] for h in hangs])
    e = np.array([h["error_deg"] for h in hangs])
    wt = 1 / e**2
    mean = float(np.sum(wt * v) / wt.sum())
    err_stat = float(1 / np.sqrt(wt.sum()))
    ndf = len(v) - 1
    chi2 = float(np.sum(wt * (v - mean) ** 2))
    scale = float(np.sqrt(max(chi2 / ndf, 1.0))) if ndf > 0 else 1.0
    cam_scale = float(np.sqrt(max(cam_chi2 / cam_ndf, 1.0))) if cam_ndf > 0 else 1.0
    scale = max(scale, cam_scale)
    shared = lambda k: float(np.sum(wt * np.array([h[k] for h in hangs])) / wt.sum())  # noqa: E731
    label = f"hangs ({len(v)}, scatter-checked)" if ndf > 0 else "one hang (no scatter test)"
    terms = {label: err_stat * scale}
    if len(rows) > 1:
        terms["photos: lens, row model, row screen (same each hang)"] = shared("com")
        if not both_sides:
            terms["photos: perspective (string on one side of the row)"] = shared("persp")
        if same_smr:
            terms["FARO SMR points (same points each hang)"] = shared("faro_smr")
    else:  # one burst: its own budget, as wires gave it
        terms[label] = float(np.sqrt(err_stat**2 + rows[0]["com"] ** 2 + rows[0]["persp"] ** 2 * (not both_sides)))
    bud = json.load(open(files[0]))[key.replace("_deg", "_budget")]["terms"]
    terms |= {k: v_ for k, v_ in bud.items() if "(estimate)" in k}
    total = float(np.sqrt(sum(t**2 for t in terms.values())))
    return dict(
        key=key,
        mean_deg=mean,
        error_deg=total,
        stat_deg=err_stat,
        scale=scale,
        chi2=chi2,
        ndf=ndf,
        camera_chi2=cam_chi2,
        camera_ndf=cam_ndf,
        perspective_averaged=both_sides,
        smr_points_shared=same_smr,
        hangs=[
            dict(
                files=h["files"],
                label=" + ".join(Path(f).parent.name or Path(f).stem for f in h["files"]),
                value_deg=h["value_deg"],
                error_deg=h["error_deg"],
                cameras=h["cameras"],
            )
            for h in hangs
        ],
        terms=terms,
    )


def cmd_combine(a):
    from . import site_plots
    from .plots import save

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for key, label in (("theta_gravity_deg", "Wires vs gravity"), ("theta_smr_deg", "Wires vs SMRs")):
        c = combine(a.files, key)
        res[key] = c
        p = 1 - __import__("scipy.stats", fromlist=["chi2"]).chi2.cdf(c["chi2"], c["ndf"]) if c["ndf"] else float("nan")
        print(
            f"{label}: {c['mean_deg']:+.4f} +- {c['error_deg']:.4f} deg from {len(c['hangs'])} hang"
            + ("s " if len(c["hangs"]) > 1 else " ")
            + (
                f"(scatter chi2 {c['chi2']:.1f} for {c['ndf']}, p = {p:.2f}"
                if c["ndf"]
                else "(one hang: no scatter test"
            )
            + (f"; hangs scatter more than their errors: error scaled x{c['scale']:.2f})" if c["scale"] > 1 else ")")
        )
        if c["camera_ndf"]:
            pc = 1 - __import__("scipy.stats", fromlist=["chi2"]).chi2.cdf(c["camera_chi2"], c["camera_ndf"])
            print(
                f"  cameras on the same hang: chi2 {c['camera_chi2']:.1f} for {c['camera_ndf']} "
                f"(photo errors only), p = {pc:.2f}"
            )
        save(site_plots.combine_figure(c, label), out / f"combined_{key[6:-4]}.png")
        save(
            site_plots.budget_figure(c["terms"], c["error_deg"], f"{label}, combined: error terms"),
            out / f"budget_combined_{key[6:-4]}.png",
        )
    _dump(res, out / "combined.json")
    print(f"wrote {out}")


def cmd_encoder(a):
    from . import faro, site_plots
    from .plots import save

    pts = faro.read_points(a.faro)
    sets = faro.settings_from_points(pts)
    with open(a.encoder, newline="") as fh:
        enc = {
            r[0].strip(): float(r[1]) for r in csv.reader(fh) if r and not r[0].startswith("#") and r[0] != "setting"
        }
    names = [k for k in sets if k in enc]
    skipped = [k for k in sets if k not in enc]
    rot = faro.grid_rotations({k: sets[k] for k in names}, {k: enc[k] for k in names})
    x = np.array([enc[k] for k in names])
    chk = faro.encoder_map_checked(x, rot["angle_deg"])
    m, m_all, flagged = chk["map"], chk["map_all"], [names[i] for i in chk["flagged"]]
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    save(site_plots.encoder_figure(x, rot["angle_deg"], m, flagged=chk["flagged"]), out / "encoder_map.png")
    _dump(
        dict(
            map=m,
            map_all_settings=m_all,
            flagged=flagged,
            flagged_heldout_deg=chk["flagged_heldout_deg"],
            rotations=rot,
            settings=names,
            skipped=skipped,
        ),
        out / "encoder_map.json",
    )
    print(
        f"{len(names)} settings"
        + (f"; no encoder value for {', '.join(skipped)}: not used (add them to the CSV)" if skipped else "")
    )
    print(
        f"map: {m['order']} harmonics, {m['peak_to_peak_deg']:.4f} deg peak to peak; "
        f"after it {m['heldout_rms_deg']:.4f} deg rms (held out)"
    )
    if flagged:
        off = ", ".join(f"{n} ({v:+.4f} deg)" for n, v in zip(flagged, chk["flagged_heldout_deg"]))
        print(f"  check these settings (far off the map; typo or bump?): {off}")
        print(
            f"  with every setting kept: {m_all['order']} harmonics, {m_all['heldout_rms_deg']:.4f} deg rms (held out)"
        )
    print(f"grid wobble (swing) up to {max(rot['swing_deg']):.4f} deg")
    print(f"wrote {out}")


def cmd_lens(a):
    from .camera import load_camera
    from .io import load
    from .lens import fit_lens, line_points, lines_figure
    from .plots import save

    base = load_camera(a.camera)
    lines, size, first = [], None, None
    for ph_path in a.photos:
        ph = load(ph_path)
        size = (ph.rgb.shape[1], ph.rgb.shape[0])
        for kind, (x0, y0, x1, y1) in [("edge", ln) for ln in a.line or []] + [
            ("dark", ln) for ln in a.dark_line or []
        ]:
            P = line_points(ph, (x0, y0), (x1, y1), kind)
            if len(P) >= 20:
                lines.append(P)
                if first is None or first[0] == ph_path:
                    first = (ph_path, (first[1] if first else []) + [P])
            else:
                print(
                    f"  {ph.name}: no {kind} line found along ({x0:.0f}, {y0:.0f}) to ({x1:.0f}, {y1:.0f}): "
                    "check the ends"
                )
    if not lines:
        raise SystemExit("no line found")
    if len(lines) < 2:
        print("  [warn] one line only: k1 rests on its bend alone; add lines on the other side of the centre")
    r = fit_lens(lines, size, base.f_px, k2=a.k2, base=base)
    cam = r["camera"]
    cam.k1_err = max(abs(r["k1_err_abs"] / r["k1"]) if r["k1"] else 1.0, 0.05)
    cam.name = f"{base.name or 'camera'}; k from {r['n_lines']} straight lines"
    cam.to_json(a.output)
    print(
        f"k1 = {r['k1']:.5f} +- {r['k1_err_abs']:.5f}"
        + (f", k2 = {r['k2']:.6f} +- {r['k2_err_abs']:.6f}" if a.k2 else "")
        + f"  ({r['n_lines']} lines, {r['n_points']} points)"
    )
    print(
        f"line straightness: {r['rms_before_px']:.2f} px rms without the lens model, {r['rms_after_px']:.2f} px with it"
    )
    if r["n_dropped"]:
        print(
            f"  {r['n_dropped']} stray points dropped (> 4 x robust rms from their line); "
            f"with every point k1 = {r['k1_all']:.5f}"
        )
    if r["rms_after_px"] > 0.5:
        print(
            "  [warn] the lines are not straight to 0.5 px even with the lens model: "
            "check what was found (other edges, glare, a bent edge)"
        )
    if r["reach"] < 0.6:
        print(
            "  [warn] the lines stay near the centre (reach {:.0%} of the half-diagonal): "
            "add lines near the edges".format(r["reach"])
        )
    fig_path = Path(a.output).with_name("lens_lines.png")
    ph0 = load(first[0])
    save(lines_figure(ph0, first[1], r), fig_path)
    print(f"wrote {a.output} (use it as --camera) and {fig_path} (check that each line follows one edge)")


def cmd_demo(a):
    from . import synth

    out = Path(a.output)
    t = synth.make_burst(out, n_photos=a.n, seed=a.seed)
    print(f"wrote a synthetic burst to {out} (true answers in truth.json). Try:")
    print(f"  spectrotation string {out}/SYN_*.png --marks {out}/marks.json --camera {out}/camera.json -o {out}/hang1")
    print(f"  spectrotation wires {out}/faro.csv --photos {out}/hang1/results.json --string string_low string_high \\")
    print(
        f"      --smrs grid1 grid2 grid3 grid4 --screen screen1 screen2 screen3 screen4 --beam-spot beam_spot "
        f"-o {out}/hang1"
    )
    print(f"  (true: string vs wire normal {t['delta_deg']:+.4f}, wires vs gravity {t['wire_deg']:+.4f} deg)")


def register(sub):
    s = sub.add_parser("mark", help="mark the zero order, row, string and square on one photo (opens a window)")
    s.add_argument("photo", help="a photo of the burst (with --lit: a dark frame, for the zero order and the row)")
    s.add_argument("--lit", help="split burst: a lit frame, for the string and the square")
    s.add_argument("--string-points", action="store_true", help="fallback: click points along the string (no tracing)")
    s.add_argument("-o", "--output", default="marks.json", help="where to write the marks (default marks.json)")
    s.set_defaults(func=cmd_mark)
    s = sub.add_parser(
        "check", help="quick look at one photo while setting up (spots, saturation, string offset, tilt)"
    )
    s.add_argument("photo", help="one photo from the camera's pose")
    s.add_argument("--marks", required=True, help="marks.json (from `spectrotation mark`)")
    s.add_argument("--camera", default="eos-rp-50mm", help="preset (eos-rp-50mm, eos-rp-16mm) or camera.json")
    s.add_argument("--laser", default="green", choices=["green", "red", "blue"], help="laser colour (default green)")
    s.add_argument("-o", "--output", default="check.png", help="picture of what was found")
    s.set_defaults(func=cmd_check)
    s = sub.add_parser("string", help="one burst: the string's angle to the wire normal, with checks")
    s.add_argument("photos", nargs="+", help="the photos (with --row-photos: the lit frames, string and square)")
    s.add_argument(
        "--row-photos", nargs="+", help="dark frames for the row, when the string is in separate (lit) frames"
    )
    s.add_argument(
        "--square-photos",
        nargs="+",
        help="frames with the lights on (same pose) for the square, when it does not show in the photos",
    )
    s.add_argument(
        "--tilt-deg",
        nargs=2,
        type=float,
        metavar=("A", "B"),
        help="fallback when no square is in view: the camera's tilt off square (as `check` prints it)",
    )
    s.add_argument("--tilt-err", type=float, default=0.5, help="error of the typed tilt (deg; default 0.5)")
    s.add_argument(
        "--no-string-photos", nargs="+", help="frames with the string removed (same pose): checks the string's pull"
    )
    s.add_argument("--marks", required=True, help="marks.json (from `spectrotation mark`, or written by hand)")
    s.add_argument(
        "--camera", default="eos-rp-50mm", help="preset (eos-rp-50mm, eos-rp-16mm), camera.json, or f_mm/pixel_um"
    )
    s.add_argument("--laser", default="green", choices=["green", "red", "blue"], help="laser colour (default green)")
    s.add_argument("-o", "--output", default="hang1", help="output folder (default hang1)")
    s.set_defaults(func=cmd_string)
    s = sub.add_parser("wires", help="with the FARO points: wires vs gravity and vs the SMRs")
    s.add_argument("faro", help="FARO export (CAM2 text) or CSV name,x,y,z (mm, z up)")
    s.add_argument("--photos", required=True, help="results.json of `spectrotation string`")
    s.add_argument("--string", nargs=2, required=True, metavar=("LOW", "HIGH"), help="names of the string end points")
    s.add_argument(
        "--smrs", nargs="+", required=True, help="names of the grid SMRs (the first two: the reference pair)"
    )
    s.add_argument("--screen", nargs="*", help="names of other points on the screen (at least one)")
    s.add_argument("--beam-spot", help="name of the FARO point at the beam spot on the grid (checks the hang)")
    s.add_argument("--point-err-mm", type=float, default=0.02, help="FARO point error per axis (mm)")
    s.add_argument("--estimates", help="JSON {term: deg} to replace the site-plan estimates")
    s.add_argument("-o", "--output", default="hang1", help="output folder (default hang1)")
    s.set_defaults(func=cmd_wires)
    s = sub.add_parser("combine", help="several hangings / cameras: one number, the scatter test, the total error")
    s.add_argument("files", nargs="+", help="wires.json of each hang (from `spectrotation wires`)")
    s.add_argument("-o", "--output", default="combined", help="output folder (default combined)")
    s.set_defaults(func=cmd_combine)
    s = sub.add_parser("encoder", help="grid rotation per setting from the SMRs, and the encoder map")
    s.add_argument("faro", help="FARO export with points named <setting>_grid<k>")
    s.add_argument("--encoder", required=True, help="CSV with columns setting, encoder reading (deg)")
    s.add_argument("-o", "--output", default="encoder", help="output folder (default encoder)")
    s.set_defaults(func=cmd_encoder)
    s = sub.add_parser(
        "lens", help="lens distortion (k1) from lines that are straight in the world, e.g. for raw files"
    )
    s.add_argument("photos", nargs="+", help="photos with the lines (all from the same camera and lens setting)")
    s.add_argument(
        "--line",
        nargs=4,
        type=float,
        action="append",
        metavar=("X0", "Y0", "X1", "Y1"),
        help="ends of a straight light/dark edge in the photo (px); repeat for each one; near the borders is best",
    )
    s.add_argument(
        "--dark-line",
        nargs=4,
        type=float,
        action="append",
        metavar=("X0", "Y0", "X1", "Y1"),
        help="ends of a thin dark straight line (a taut string, a seam); repeat for each one",
    )
    s.add_argument("--camera", default="50/5.76", help="start values (preset, camera.json or f_mm/pixel_um)")
    s.add_argument("--k2", action="store_true", help="also fit k2 (wide lenses, lines reaching the corners)")
    s.add_argument("-o", "--output", default="camera.json", help="the camera file to write (default camera.json)")
    s.set_defaults(func=cmd_lens)
    s = sub.add_parser("demo", help="write a synthetic burst with a known answer, to try the commands")
    s.add_argument("-n", type=int, default=5, help="number of photos (default 5)")
    s.add_argument(
        "--seed",
        type=int,
        default=0,
        help="noise seed: another seed gives a second burst of the same hang (as a second camera would)",
    )
    s.add_argument("-o", "--output", default="demo", help="output folder (default demo)")
    s.set_defaults(func=cmd_demo)
