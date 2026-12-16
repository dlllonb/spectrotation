"""Command line.

  spectrotation calibrate BOARD_PHOTOS... --reference REF.JPG --f-px 8800 [--screen-offset-mm 60] -o calibration.json
  spectrotation measure calibration.json PHOTOS... --targets targets.json [--settings settings.csv]
                        [--encoder encoder.csv] [--all-m1] -o outdir/

targets.json: {"<photo name>": [[xA, yA], [xB, yB]], ...} full-frame pixels; a key "*" applies to every photo; optional
              "depth_mm" (one number or one per target), "pix_err" (1-sigma error of each target position, px) and
              "depth_err_mm" (1-sigma error of each target depth, independent; default 30 mm) and "wall_err_deg" (the joint
              wall model's uncertainty on this chord's angle, used with a joint-wall calibration).
settings.csv: photo,setting   (photo = file name without extension; settings in order of first appearance; default:
              every photo its own setting)
encoder.csv:  setting,value   (deg; comparison only, never used in the analysis)
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__


def _targets(path, names):
    from .reference import Targets

    d = json.load(open(path))
    depth = d.pop("depth_mm", 0.0)
    pix_err = d.pop("pix_err", 0.0)
    depth_err = d.pop("depth_err_mm", None)
    wall_err = d.pop("wall_err_deg", None)
    out = {}
    for n in names:
        key = n if n in d else (n.replace("IMG_", "") if n.replace("IMG_", "") in d else "*")
        if key not in d:
            raise SystemExit(f"no targets for photo {n} in {path}")
        out[n] = Targets.from_pixels(*d[key], depth_mm=depth, pix_err=pix_err)
        if depth_err is not None:
            out[n].depth_err_mm = float(depth_err)
        if wall_err is not None:
            out[n].wall_err_deg = float(wall_err)
    return out


def _csv(path):
    with open(path, newline="") as fh:
        return [r for r in csv.reader(fh) if r and not r[0].startswith("#")]


def _finite(o):
    """NaN / inf -> None, so results.json is valid JSON for any reader."""
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, np.ndarray):
        return _finite(o.tolist())
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def _json_default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)


def cmd_calibrate(a):
    """`spectrotation calibrate`: write the calibration JSON and its plot (m7)."""
    from . import plots
    from .calibrate import calibrate
    from .io import load

    cal, rep = calibrate(
        a.boards, a.reference, f_px=a.f_px, screen_offset_mm=a.screen_offset_mm, screen_boards=a.screen_boards
    )
    cal.to_json(a.output)
    print(
        f"wrote {a.output}; boards: "
        + ", ".join(
            f"{b} ({p['n_corners']} corners{'' if p['used'] else ', not used'})" for b, p in rep["boards"].items()
        )
    )
    png = Path(a.output).with_suffix(".png")
    plots.save(plots.calibration(cal, rep, load(a.boards[0], full_size=cal.size)), png)
    print("wrote", png)


def cmd_measure(a):
    """`spectrotation measure`: one photo gives the single-image result, several the combined result."""
    from . import plots
    from . import spots as sp
    from .geometry import Calibration
    from .io import load
    from .single import geometry_budget, measure_spots

    cal = Calibration.from_json(a.calibration)
    paths = [Path(p) for p in a.photos]
    names = [p.stem for p in paths]
    tg = _targets(a.targets, names)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    if len(paths) == 1:
        ph = load(paths[0], full_size=cal.size)
        spots = sp.detect(ph)
        from .single import Options

        o1 = Options(reject_sigma=a.reject_sigma, spot_term=a.spot_term)
        res = measure_spots(spots, tg[names[0]], cal, photo=names[0], options=o1)
        if ph.resaved:
            res.flags.append("re-saved at lower resolution")
        geo = geometry_budget(spots, tg[names[0]], cal, res, options=o1)
        summary = dict(
            mode="single image",
            photo=names[0],
            theta_deg=res.theta_deg,
            stat_err_deg=res.stat_err_deg,
            geometry_err_deg=geo["Total"],
            geometry_budget=geo,
            flags=res.flags,
            describe=res.describe,
            n_orders=len(res.orders),
            n_saturated=res.n_saturated,
        )
        json.dump(_finite(summary), open(out / "results.json", "w"), indent=1, default=_json_default, allow_nan=False)
        plots.save(plots.single_photo(res, ph, tg[names[0]], cal, geo), out / f"m1_single_photo_{names[0]}.png")
        plots.save(plots.budget(geo, "Grid angle vs chord (absolute)"), out / "m6_budget_absolute.png")
        print(
            f"{names[0]}: grid angle vs chord {res.theta_deg:+.4f} +- {res.stat_err_deg:.4f} (fit) "
            f"+- {geo['Total']:.4f} (geometry) deg; flags: {res.flags or 'none'}"
        )
        return
    from .multi import measure as multi_measure

    settings = {n: n for n in names}
    if a.settings:
        rows = {r[0].strip().replace(".JPG", "").replace(".jpg", ""): r[1].strip() for r in _csv(a.settings)}
        settings = {n: rows.get(n, rows.get(n.replace("IMG_", ""), n)) for n in names}
    order = sorted(
        range(len(names)), key=lambda i: list(dict.fromkeys(settings[n] for n in names)).index(settings[names[i]])
    )
    paths, names = [paths[i] for i in order], [names[i] for i in order]
    from .single import Options

    opts = Options(photo_use="all" if a.all_photos else "unflagged",
                   scatter="per_setting" if a.per_setting_scatter else "pooled",
                   reference="best" if a.best_reference else "given", network=a.network,
                   singles_in_reference=a.singles_in_reference, reject_sigma=a.reject_sigma,
                   spot_term=a.spot_term)
    res = multi_measure(paths, settings, tg, cal, options=opts)
    encoder = {r[0].strip(): float(r[1]) for r in _csv(a.encoder)} if a.encoder else None
    report = None
    if encoder:
        from .report import encoder_comparison

        report = encoder_comparison(res, encoder)
    summary = dict(
        mode="multiple images",
        photo_use=opts.photo_use,
        scatter=opts.scatter,
        reference_choice=opts.reference,
        reference=res.reference,
        factor=res.factor,
        factor_sys=res.factor_sys,
        orders=res.orders,
        zero_deg=res.zero,
        zero_err_deg=res.zero_err,
        sigma_single_deg=res.sigma_single,
        geometry_budget=res.geometry,
        photos=res.photos,
        settings=res.settings,
        notes=res.notes,
        network=res.network,
        encoder_comparison=report,
    )
    json.dump(_finite(summary), open(out / "results.json", "w"), indent=1, default=_json_default, allow_nan=False)
    with open(out / "photos.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "photo",
                "setting",
                "theta_combined_deg",
                "theta_single_deg",
                "single_err_deg",
                "crosscheck_deg",
                "lit",
                "flags",
            ]
        )
        for n, p in res.photos.items():
            w.writerow(
                [
                    n,
                    p["setting"],
                    f"{p['combined']:.5f}",
                    f"{p['single']:.5f}",
                    f"{p['single_err']:.5f}",
                    f"{p['crosscheck']:+.5f}" if np.isfinite(p["crosscheck"]) else "",
                    int(p["lit"]),
                    "; ".join(p["flags"]),
                ]
            )
    with open(out / "settings.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "n_photos", "theta_deg", "theta_err_deg", "rotation_deg", "rotation_err_deg"])
        for L, s in res.settings.items():
            w.writerow(
                [
                    L,
                    s["n"],
                    f"{s['theta']:.5f}",
                    f"{s['theta_err']:.5f}",
                    f"{s['rotation']:.5f}",
                    f"{s['rotation_err']:.5f}",
                ]
            )
    plots.save(plots.photo_angles(res), out / "m2_photo_angles.png")
    plots.save(plots.rotations(res, encoder), out / "m3_rotations.png")
    if report:
        plots.save(plots.encoder_pairs(report), out / "m4_measured_minus_encoder.png")
    labels = list(res.settings)
    for L in labels[1:]:
        plots.save(
            plots.budget(res.settings[L]["budget"], f"{L} rotation w.r.t. {labels[0]}"),
            out / f"m6_budget_{L.replace(' ', '_')}.png",
        )
    plots.save(plots.budget(res.geometry, "Grid angle vs chord (absolute)"), out / "m6_budget_absolute.png")
    if a.all_m1:
        for p, n in zip(paths, names):
            ph = load(p, full_size=cal.size)
            r = measure_spots(sp.detect(ph), tg[n], cal, photo=n)
            plots.save(plots.single_photo(r, ph, tg[n], cal), out / f"m1_single_photo_{n}.png")
    for L, s in res.settings.items():
        print(
            f"{L}: theta {s['theta']:+.4f} +- {s['theta_err']:.4f} deg; rotation w.r.t. {labels[0]} "
            f"{s['rotation']:+.4f} +- {s['rotation_err']:.4f} deg ({s['n']} photos)"
        )
    if res.network and res.network.get("settings"):
        N = res.network
        print(f"network (all pairs; chi2 {N['chi2']:.1f} for {N['dof']} dof, residuals in units of the photo error):")
        for L, s in N["settings"].items():
            print(f"  {L}: rotation w.r.t. {labels[0]} {s['rotation']:+.4f} +- {s['err']:.4f} deg "
                  f"(photos {s['photo_err']:.4f}, other {s.get('other_photo_err', 0):.4f}, "
                  f"conversion {s['conversion_err']:.4f}; {s['n_obs']} pairs)")
        for note in N.get("notes", []):
            print(f"  note: {note}")
    flagged = {n: p["flags"] for n, p in res.photos.items() if p["flags"]}
    for n, f in flagged.items():
        print(f"  flagged {n}: {'; '.join(f)}")
    print(f"wrote {out}")


def main(argv=None):
    """Command-line entry point."""
    ap = argparse.ArgumentParser(prog="spectrotation", description="Wire-grid rotation from diffraction photos.")
    ap.add_argument("--version", action="version", version=f"spectrotation {__version__}")
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("calibrate", help="camera + screen geometry from ChArUco board photos and a reference photo")
    c.add_argument("boards", nargs="+")
    c.add_argument("--reference", required=True, help="a photo of the spectrum (the fit start for all photos)")
    c.add_argument("--f-px", type=float, required=True, help="focal length in pixels")
    c.add_argument("--screen-offset-mm", type=float, default=0.0, help="screen surface in front of the board plane")
    c.add_argument("--screen-boards", nargs="*", help="labels of the boards on the screen plane (default: all used)")
    c.add_argument("-o", "--output", default="calibration.json")
    m = sub.add_parser("measure", help="grid angle from one photo, or the combined result from several")
    m.add_argument("calibration")
    m.add_argument("photos", nargs="+")
    m.add_argument("--targets", required=True)
    m.add_argument("--settings")
    m.add_argument("--encoder", help="comparison only")
    m.add_argument("--all-m1", action="store_true", help="also the single-image plot of every photo")
    m.add_argument("--all-photos", action="store_true",
                   help="use every photo in the means (no frame selection); flags kept as labels")
    m.add_argument("--per-setting-scatter", action="store_true",
                   help="photo-to-photo error of each rotation from its settings' own photos (3+), not pooled")
    m.add_argument("--best-reference", action="store_true",
                   help="reference photo: the first setting's photo with the most orders (not the calibration's)")
    m.add_argument("--network", action="store_true",
                   help="also compare every setting with every other one and fit the setting angles to all pairs")
    m.add_argument("--singles-in-reference", action="store_true",
                   help="single-image fits of every registered photo in the reference photo's pixels")
    m.add_argument("--reject-sigma", type=float, default=None,
                   help="drop spots whose 2-D residual exceeds this x 1.4826 x the median residual length (>= 1 px) "
                        "and refit (e.g. 5: ~8.7 sigma per axis for Gaussian residuals)")
    m.add_argument("--spot-term", action="store_true",
                   help="add the photo's own psi fit error as a 'Spot pattern' term of the absolute budget")
    m.add_argument("-o", "--output", default="spectrotation_out")
    a = ap.parse_args(argv)
    if a.cmd == "calibrate":
        cmd_calibrate(a)
    elif a.cmd == "measure":
        cmd_measure(a)
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
