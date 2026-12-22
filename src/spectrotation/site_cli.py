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


# The burst's photo error in parts, by what each part is shared with (combine builds the covariance between bursts
# from these): each burst alone; the camera pose (speckle: the spot texture repeats at one pose); the pose, and the
# camera when the string stays on one side of the row (perspective); the camera (lens); every burst (row model and
# row screen: one row, one laser).
PHOTO_PARTS = {
    "speckle": ("speckle",),
    "perspective": ("perspective", "perspective (typed tilt)"),
    "lens": ("lens",),
    "row": ("row_model", "row_screen"),
}


def _photo_split(terms: dict) -> dict:
    q = lambda ks: float(np.sqrt(sum(terms[k] ** 2 for k in ks if np.isfinite(terms[k]))))  # noqa: E731
    named = [k for ks in PHOTO_PARTS.values() for k in ks]
    out = {part: q([k for k in ks if k in terms]) for part, ks in PHOTO_PARTS.items()}
    return dict(burst=q([k for k in terms if k not in named]), **out)


def _est(path, base):
    """The site-plan estimates, with the measured values from --estimates (a JSON {name: deg}) in their place."""
    est = dict(base)
    if path:
        given = json.load(open(path))
        names = set(ESTIMATES_GRAVITY) | set(ESTIMATES_SMR)
        unknown = sorted(set(given) - names)
        if unknown:
            raise ValueError(f"--estimates: unknown term(s) {unknown}; the names are {sorted(names)}")
        est.update({k: float(v) for k, v in given.items() if k in base})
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
    # each point's error: the FARO's (--point-err-mm), or the scatter of its repeated shots / sqrt(n) if larger
    perr = lambda n: max(a.point_err_mm, float(np.sqrt(np.mean(pts[n].sd ** 2)) / np.sqrt(pts[n].n)))  # noqa: E731
    errs = (
        [perr(n) for n in a.string],
        [perr(n) for n in list(a.string) + list(a.screen or [])],
        [perr(n) for n in a.smrs],
    )
    w = faro.wires_with_errors(
        ends, screen, smr, ph["string_vs_wire_normal_deg"], ph["error_deg"], a.point_err_mm, point_errs=errs
    )
    summary_point_errs = dict(zip(list(a.string) + list(a.screen or []) + list(a.smrs), errs[1] + errs[2]))
    tilt = faro.string_vs_vertical(ends[0], ends[1])
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    split = _photo_split(ph["terms_deg"])
    geo = ph.get("geometry", {})
    cam = ph.get("camera", {})
    summary = dict(
        wires=w,
        string=tilt,
        photos=a.photos,
        faro=Path(a.faro).name,
        string_ends_mm=[list(e) for e in ends],
        smr_mm=[list(p) for p in smr],
        string_side=geo.get("string_side", 0),  # +1 right of the row as seen in the upright photo, -1 left, 0 unknown
        camera_id=f"{cam.get('name', '')} {cam.get('f_px', 0):.0f} {cam.get('body') or ''}".strip(),
        glare_px=geo.get("glare_px"),
        point_err_mm=summary_point_errs,
    )
    for key in ("theta_gravity_deg", "theta_smr_deg"):  # the photo error in parts, scaled from delta to this angle
        r = w["errors_deg"][key]["photos"] / ph["error_deg"] if ph["error_deg"] > 0 else 1.0
        w["errors_deg"][key]["photos_parts"] = {k: r * v for k, v in split.items()}
    for key, label, est0 in (
        ("theta_gravity_deg", "Wires vs gravity", ESTIMATES_GRAVITY),
        ("theta_smr_deg", "Wires vs SMRs", ESTIMATES_SMR),
    ):
        terms = {
            "string vs wire normal (all photo terms)": w["errors_deg"][key]["photos"],
            "FARO points": w["errors_deg"][key]["faro_points"],
        }
        est = _est(a.estimates, est0)
        if "SMR seating" in est and all(pts[n].n >= 2 for n in a.smrs):
            # each SMR re-seated and shot several times: the seating scatter is in the SMR points' errors (scatter /
            # sqrt n), so the estimate would count it twice
            est.pop("SMR seating")
            print("  SMR seating: measured from the repeated SMR shots (the estimate is not added)")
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


TERM_LABELS = {
    "burst": "photos, each burst",
    "speckle": "speckle (per camera pose)",
    "perspective": "perspective (per camera)",
    "lens": "lens (per camera)",
    "row": "row model and row screen",
    "faro_ss": "FARO string and screen points",
    "faro_smr": "FARO SMR points",
}


def _read_wires(f, key):
    w = json.load(open(f))
    e = w["wires"]["errors_deg"][key]
    parts = e.get("photos_parts")
    old = parts is None
    if old:  # a wires.json from before the parts were stored: everything counted as this burst's own
        parts = dict(burst=e["photos"], speckle=0.0, perspective=0.0, lens=0.0, row=0.0)
    ss, smr = e.get("faro_string_screen", e["faro_points"]), e.get("faro_smr", 0.0)
    k = e["faro_points"] / np.hypot(ss, smr) if np.hypot(ss, smr) > 0 else 1.0  # the parts add up to the total
    rnd = lambda x: json.dumps(np.round(np.asarray(x, float), 3).tolist()) if x is not None else str(f)  # noqa: E731
    return dict(
        file=str(f),
        value=w["wires"][key],
        sig=dict(parts, faro_ss=ss * k, faro_smr=smr * k),
        hang=rnd(w.get("string_ends_mm")),
        smr=rnd(w.get("smr_mm")),
        camera=w.get("camera_id") or str(f),
        glare=np.asarray(w["glare_px"], float) if w.get("glare_px") is not None else None,
        side=w.get("string_side", 0) or 1,  # unknown: counted as one side (the perspective does not cancel)
        old=old,
    )


def _shares(rows) -> dict:
    """For each error part, the correlation matrix between the bursts (1: the same error; side x side for the
    perspective, which flips sign with the side of the row the string is on)."""
    n = len(rows)
    same = lambda k: np.array([[float(r[k] == q[k]) for q in rows] for r in rows])  # noqa: E731
    cam = same("camera")

    def near(r, q):
        return r["camera"] == q["camera"] and (
            r["file"] == q["file"]
            or (r["glare"] is not None and q["glare"] is not None and np.linalg.norm(r["glare"] - q["glare"]) < 5.0)
        )

    # one camera pose = the bursts linked by "same camera, zero order within 5 px", taken as connected groups (a
    # camera creeping 3 px per hang is one pose throughout; pairwise links alone would not give a valid covariance)
    group = list(range(n))

    def root(i):
        while group[i] != i:
            i = group[i]
        return i

    for i in range(n):
        for j in range(i):
            if near(rows[i], rows[j]):
                group[root(i)] = root(j)
    pose_of = [root(i) for i in range(n)]

    side = np.array([r["side"] for r in rows], float)
    return dict(
        burst=np.eye(n),
        speckle=np.array([[float(pose_of[i] == pose_of[j]) for j in range(n)] for i in range(n)]),
        perspective=cam * np.outer(side, side),
        lens=cam,
        row=np.ones((n, n)),
        faro_ss=same("hang"),
        faro_smr=same("smr"),
    )


def _inv(C):
    return np.linalg.inv(C + np.eye(len(C)) * 1e-12 * np.trace(C) / len(C))


def _chi2(v, w, C):
    """chi2 of the residuals from the weighted mean, with their own covariance (rank n - 1; exact for any weights)."""
    P = np.eye(len(v)) - np.outer(np.ones(len(v)), w)
    r = P @ v
    return float(r @ np.linalg.pinv(P @ C @ P.T, rcond=1e-10) @ r)


def _weights(R, sig, idx):
    """Weights for the bursts idx: the least variance wᵀ Cw w with every weight >= 0 (summing to 1). Cw has each shared
    error at its mean size over the bursts that share it, and the perspective without its sign: the weights neither
    'cancel' a shared error by leaning on small differences in its size (e.g. +4 and -3 on two bursts of one pose) nor
    rely on the perspective's sign model; the error of the mean then uses the true covariance."""
    from scipy.optimize import minimize

    Cw = np.zeros((len(idx), len(idx)))
    for k, Rk in R.items():
        Rk = np.abs(Rk[np.ix_(idx, idx)])
        s = np.array([sig[k][i] for i in idx])
        sbar = Rk @ s / Rk.sum(1)
        Cw += Rk * np.outer(sbar, sbar)
    n = len(idx)
    if n == 1:
        return np.ones(1)
    scale = np.trace(Cw) / n
    A = Cw / scale
    w0 = 1 / np.diag(A)
    w0 /= w0.sum()
    res = minimize(
        lambda w: w @ A @ w,
        w0,
        jac=lambda w: 2 * A @ w,
        bounds=[(0, 1)] * n,
        constraints=[dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones(n))],
        method="SLSQP",
        options=dict(ftol=1e-14, maxiter=500),
    )
    w = np.clip(res.x, 0, None) if res.success else w0
    return w / w.sum()


def combine(files, key="theta_gravity_deg"):
    """Several bursts (hangs of the string, cameras): one value, the scatter tests, and the total error.

    Each burst's error is split into parts by what it is shared with: the burst alone (photos, colour channels,
    string tracer); its camera pose (speckle); its camera (lens; the perspective, with the sign of the side of the
    row the string is on, so it cancels when the string alternates sides); every burst (row model, row screen); its
    hang (the FARO string and screen points: two cameras on one hang share them); the SMR points (shared when the
    hangs use the same ones). From these the covariance between the bursts is built, and the mean is the
    least-squares mean with that covariance; each part's share of the error is listed. The bursts must agree within
    their errors (chi2 over all bursts, and between cameras on the same hang); if they do not, the error is scaled up
    by sqrt(chi2/ndf), never down. The site-plan estimates are the same for every burst and are added at the end."""
    rows = [_read_wires(f, key) for f in files]
    seen = {}
    for r in rows:
        sig_key = json.dumps([r["value"], r["sig"], r["hang"], r["camera"]], sort_keys=True, default=str)
        if sig_key in seen:
            raise ValueError(f"{r['file']} and {seen[sig_key]} are the same burst: give each burst once")
        seen[sig_key] = r["file"]
    bkey = key.replace("_deg", "_budget")
    ests = [{k: v_ for k, v_ in json.load(open(f))[bkey]["terms"].items() if "(estimate)" in k} for f in files]
    if any(e != ests[0] for e in ests[1:]):
        raise ValueError(
            "the files carry different estimates (--estimates, or SMR seating measured in some only): run wires "
            "on all of them the same way"
        )
    v = np.array([r["value"] for r in rows])
    R = _shares(rows)
    Ck = {k: R[k] * np.outer(*[[r["sig"][k] for r in rows]] * 2) for k in R}
    C = sum(Ck.values())
    # the weights do not lean on the perspective's sign or on small differences between shared errors (_weights); the
    # error uses the true covariance, so the perspective cancels only as far as the sides balance
    sig = {k: [r["sig"][k] for r in rows] for k in R}
    wt = _weights(R, sig, list(range(len(rows))))
    mean = float(wt @ v)
    chi2 = _chi2(v, wt, C)
    ndf = len(v) - 1
    var = float(wt @ C @ wt)
    hang_keys = list(dict.fromkeys(r["hang"] for r in rows))
    hangs, cam_chi2, cam_ndf = [], 0.0, 0
    for h in hang_keys:
        idx = [i for i, r in enumerate(rows) if r["hang"] == h]
        sub = C[np.ix_(idx, idx)]
        w_h = _weights(R, sig, idx)
        m = float(w_h @ v[idx])
        c2 = _chi2(v[idx], w_h, sub)
        cam_chi2 += c2
        cam_ndf += len(idx) - 1
        hangs.append(
            dict(
                files=[rows[i]["file"] for i in idx],
                label=" + ".join(Path(rows[i]["file"]).parent.name or Path(rows[i]["file"]).stem for i in idx),
                value_deg=m,
                error_deg=float(np.sqrt(w_h @ sub @ w_h)),
                cameras=len(idx),
            )
        )
    scale = float(np.sqrt(max(chi2 / ndf, 1.0))) if ndf > 0 else 1.0
    cam_scale = float(np.sqrt(max(cam_chi2 / cam_ndf, 1.0))) if cam_ndf > 0 else 1.0
    scale = max(scale, cam_scale)
    terms = {TERM_LABELS[k]: float(np.sqrt(max(wt @ Ck[k] @ wt, 0.0))) for k in Ck}
    terms = {k: t for k, t in terms.items() if t > 1e-9}  # parts that cancel or are absent
    if scale > 1:
        terms["scatter beyond the errors"] = float(np.sqrt(scale**2 - 1) * np.sqrt(var))
    terms |= ests[0]
    total = float(np.sqrt(sum(t**2 for t in terms.values())))
    return dict(
        key=key,
        mean_deg=mean,
        error_deg=total,
        stat_deg=float(np.sqrt(var)),
        scale=scale,
        chi2=chi2,
        ndf=ndf,
        camera_chi2=cam_chi2,
        camera_ndf=cam_ndf,
        weights=dict(zip([r["file"] for r in rows], wt.tolist())),
        bursts=[
            dict(
                file=r["file"],
                label=Path(r["file"]).parent.name or Path(r["file"]).stem,
                hang=hang_keys.index(r["hang"]) + 1,
                value_deg=float(v[i]),
                error_deg=float(np.sqrt(C[i, i])),
            )
            for i, r in enumerate(rows)
        ],
        old_files=[r["file"] for r in rows if r["old"]],
        hangs=hangs,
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
        from scipy.stats import chi2 as chi2_dist

        nh, nb = len(c["hangs"]), len(c["weights"])
        print(
            f"{label}: {c['mean_deg']:+.4f} +- {c['error_deg']:.4f} deg from {nh} hang{'s' if nh > 1 else ''}, "
            f"{nb} burst{'s' if nb > 1 else ''}"
            + (
                f" (bursts agree: chi2 {c['chi2']:.1f} for {c['ndf']}, p = {1 - chi2_dist.cdf(c['chi2'], c['ndf']):.2f}"
                if c["ndf"]
                else " (one burst: no scatter test"
            )
            + (f"; they scatter more than their errors: error scaled x{c['scale']:.2f})" if c["scale"] > 1 else ")")
        )
        if c["camera_ndf"]:
            print(
                f"  bursts on the same hang: chi2 {c['camera_chi2']:.1f} for {c['camera_ndf']}, "
                f"p = {1 - chi2_dist.cdf(c['camera_chi2'], c['camera_ndf']):.2f}"
            )
        if c["old_files"]:
            print(f"  [warn] {len(c['old_files'])} wires.json from an earlier version: rerun wires on them")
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
    s.add_argument(
        "--string",
        nargs=2,
        required=True,
        metavar=("END1", "END2"),
        help="names of the FARO points at the string's two ends (either order)",
    )
    s.add_argument(
        "--smrs", nargs="+", required=True, help="names of the grid SMRs (the first two: the reference pair)"
    )
    s.add_argument("--screen", nargs="*", help="names of other points on the screen (at least one)")
    s.add_argument("--beam-spot", help="name of the FARO point at the beam spot on the grid (checks the hang)")
    s.add_argument(
        "--point-err-mm",
        type=float,
        default=0.02,
        help="FARO point error per axis (mm, default 0.02); a point shot n times uses its scatter / sqrt(n) if larger",
    )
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
