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

    m = mark(a.photo, a.output)
    print(f"wrote {a.output}: zero order {m.zero_order}, {len(m.rectangles)} rectangle(s)")


def cmd_check(a):
    from .burst import quick_check

    res = quick_check(a.photo, a.marks, a.camera, a.laser, overlay=a.output)
    for lvl, msg in res:
        print(f"  [{lvl:4s}] {msg}")
    worst = "bad" if any(r[0] == "bad" for r in res) else ("warn" if any(r[0] == "warn" for r in res) else "ok")
    print({"ok": "ready: take the burst", "warn": "usable; fix the warnings if you can",
           "bad": "fix the 'bad' lines before taking the burst"}[worst] + f"  (picture: {a.output})")


def cmd_string(a):
    from . import site_plots
    from .burst import measure_burst
    from .plots import save

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    res, _ = measure_burst(a.photos, a.marks, a.camera, laser=a.laser)
    print()
    for lvl, msg in res["checks"]:
        print(f"  [{lvl:4s}] {msg}")
    print(
        f"\nstring vs wire normal: {res['string_vs_wire_normal_deg']:+.4f} +- {res['error_deg']:.4f} deg "
        f"({len(res['photos'])} photos; + = counterclockwise as seen from the camera)"
    )
    save(site_plots.string_figure(res), out / "string_vs_wire_normal.png")
    save(site_plots.budget_figure(res["terms_deg"], res["error_deg"], "String vs wire normal: error terms", None),
         out / "string_budget.png")
    _dump({k: v for k, v in res.items() if not k.startswith("_")}, out / "results.json")
    print(f"wrote {out}")


def _est(path, base):
    est = dict(base)
    if path:
        est.update(json.load(open(path)))
    return est


def cmd_wires(a):
    from . import faro, site_plots
    from .plots import save

    pts = faro.read_points(a.faro)
    need = list(a.string) + list(a.smrs) + list(a.screen or [])
    missing = [n for n in need if n not in pts]
    if missing:
        raise SystemExit(f"not in {a.faro}: {missing}; names there: {sorted(pts)[:30]}")
    ph = json.load(open(a.photos))
    ends = [pts[n].xyz for n in a.string]
    screen = ends + [pts[n].xyz for n in (a.screen or [])]
    if len(screen) < 3:
        raise SystemExit("the screen plane needs at least one --screen point besides the string ends")
    smr = [pts[n].xyz for n in a.smrs]
    w = faro.wires_with_errors(ends, screen, smr, ph["string_vs_wire_normal_deg"], ph["error_deg"], a.point_err_mm)
    tilt = faro.string_vs_vertical(ends[0], ends[1])
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(wires=w, string=tilt, photos=a.photos, faro=str(a.faro))
    for key, label, est0 in (("theta_gravity_deg", "Wires vs gravity", ESTIMATES_GRAVITY),
                             ("theta_smr_deg", "Wires vs SMRs", ESTIMATES_SMR)):
        terms = {"photos (string vs wire normal)": w["errors_deg"][key]["photos"],
                 "FARO points": w["errors_deg"][key]["faro_points"]}
        est = _est(a.estimates, est0)
        terms.update({f"{k} (estimate)": v for k, v in est.items()})
        tot = float(np.sqrt(sum(v**2 for v in terms.values())))
        summary[key.replace("_deg", "_budget")] = dict(terms=terms, total=tot)
        print(f"{label}: {w[key]:+.4f} +- {tot:.4f} deg")
        save(site_plots.budget_figure(terms, tot, f"{label}: error terms"), out / f"budget_{key[6:-4]}.png")
    print(f"string tilt from vertical {tilt['tilt_deg']:.4f} deg; signs: + = counterclockwise looking along the beam")
    _dump(summary, out / "wires.json")
    print(f"wrote {out}")


def cmd_encoder(a):
    from . import faro, site_plots
    from .plots import save

    pts = faro.read_points(a.faro)
    sets = faro.settings_from_points(pts)
    with open(a.encoder, newline="") as fh:
        enc = {r[0].strip(): float(r[1]) for r in csv.reader(fh) if r and not r[0].startswith("#") and r[0] != "setting"}
    names = [k for k in sets if k in enc]
    skipped = [k for k in sets if k not in enc]
    rot = faro.grid_rotations({k: sets[k] for k in names}, {k: enc[k] for k in names})
    x = np.array([enc[k] for k in names])
    chk = faro.encoder_map_checked(x, rot["angle_deg"])
    m, m_all, flagged = chk["map"], chk["map_all"], [names[i] for i in chk["flagged"]]
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    save(site_plots.encoder_figure(x, rot["angle_deg"], m, flagged=chk["flagged"]), out / "encoder_map.png")
    _dump(dict(map=m, map_all_settings=m_all, flagged=flagged, flagged_heldout_deg=chk["flagged_heldout_deg"],
               rotations=rot, settings=names, skipped=skipped), out / "encoder_map.json")
    print(f"{len(names)} settings" + (f"; no encoder value for {', '.join(skipped)}: not used (add them to the CSV)"
                                       if skipped else ""))
    print(f"map: {m['order']} harmonics, {m['peak_to_peak_deg']:.4f} deg peak to peak; "
          f"after it {m['heldout_rms_deg']:.4f} deg rms (held out)")
    if flagged:
        off = ", ".join(f"{n} ({v:+.4f} deg)" for n, v in zip(flagged, chk["flagged_heldout_deg"]))
        print(f"  check these settings (far off the map; typo or bump?): {off}")
        print(f"  with every setting kept: {m_all['order']} harmonics, {m_all['heldout_rms_deg']:.4f} deg rms (held out)")
    print(f"grid wobble (swing) up to {max(rot['swing_deg']):.4f} deg")
    print(f"wrote {out}")


def cmd_demo(a):
    from . import synth

    out = Path(a.output)
    t = synth.make_burst(out, n_photos=a.n)
    print(f"wrote a synthetic burst to {out} (true answers in truth.json). Try:")
    print(f"  spectrotation string {out}/SYN_*.png --marks {out}/marks.json --camera {out}/camera.json -o {out}/hang1")
    print(f"  spectrotation wires {out}/faro.csv --photos {out}/hang1/results.json --string string_low string_high \\")
    print("      --smrs grid1 grid2 grid3 grid4 --screen screen1 screen2 screen3 screen4 " f"-o {out}/hang1")
    print(f"  (true: string vs wire normal {t['delta_deg']:+.4f}, wires vs gravity {t['wire_deg']:+.4f} deg)")


def register(sub):
    s = sub.add_parser("mark", help="mark the zero order, row, string and square on one photo (opens a window)")
    s.add_argument("photo")
    s.add_argument("-o", "--output", default="marks.json")
    s.set_defaults(func=cmd_mark)
    s = sub.add_parser("check", help="quick look at one photo while setting up (spots, saturation, string offset, tilt)")
    s.add_argument("photo")
    s.add_argument("--marks", required=True)
    s.add_argument("--camera", default="eos-rp-50mm")
    s.add_argument("--laser", default="green", choices=["green", "red", "blue"])
    s.add_argument("-o", "--output", default="check.png", help="picture of what was found")
    s.set_defaults(func=cmd_check)
    s = sub.add_parser("string", help="one burst: the string's angle to the wire normal, with checks")
    s.add_argument("photos", nargs="+")
    s.add_argument("--marks", required=True, help="marks.json (from `spectrotation mark`, or written by hand)")
    s.add_argument("--camera", default="eos-rp-50mm", help="preset (eos-rp-50mm, eos-rp-16mm), camera.json, or f_mm/pixel_um")
    s.add_argument("--laser", default="green", choices=["green", "red", "blue"])
    s.add_argument("-o", "--output", default="hang1")
    s.set_defaults(func=cmd_string)
    s = sub.add_parser("wires", help="with the FARO points: wires vs gravity and vs the SMRs")
    s.add_argument("faro", help="FARO export (CAM2 text) or CSV name,x,y,z (mm, z up)")
    s.add_argument("--photos", required=True, help="results.json of `spectrotation string`")
    s.add_argument("--string", nargs=2, required=True, metavar=("LOW", "HIGH"), help="names of the string end points")
    s.add_argument("--smrs", nargs="+", required=True, help="names of the grid SMRs (the first two: the reference pair)")
    s.add_argument("--screen", nargs="*", help="names of other points on the screen (at least one)")
    s.add_argument("--point-err-mm", type=float, default=0.02, help="FARO point error per axis (mm)")
    s.add_argument("--estimates", help="JSON {term: deg} to replace the site-plan estimates")
    s.add_argument("-o", "--output", default="hang1")
    s.set_defaults(func=cmd_wires)
    s = sub.add_parser("encoder", help="grid rotation per setting from the SMRs, and the encoder map")
    s.add_argument("faro", help="FARO export with points named <setting>_grid<k>")
    s.add_argument("--encoder", required=True, help="CSV setting,value_deg")
    s.add_argument("-o", "--output", default="encoder")
    s.set_defaults(func=cmd_encoder)
    s = sub.add_parser("demo", help="write a synthetic burst with a known answer, to try the commands")
    s.add_argument("-n", type=int, default=5)
    s.add_argument("-o", "--output", default="demo")
    s.set_defaults(func=cmd_demo)
