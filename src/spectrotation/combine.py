"""Several multiple-image runs (camera positions, cameras) combined into one rotation per setting.

Each run gives its settings' rotations w.r.t. its own first setting (the network values when the run has them, else
the direct ones), so a run i contributes  rotation_i(L) = Phi(L) - Phi(first_i)  for each of its other settings. The
setting angles Phi (the first setting of the first run = 0) are a weighted least-squares fit to all of them; runs
that share settings tie the camera positions together, no link is made by hand.

Errors: each contribution carries its photo error and its conversion error (the conversion is a scale per run:
independent between cameras and camera positions, each run's own estimate of the screen geometry). The fit's
covariance is scaled by chi2/dof when the runs disagree by more than their errors (e.g. two cameras with different
conversion scales), so a disagreement widens the result instead of being averaged away. The photo-only error is the
same fit with photo errors alone (what the photos give if the conversion were exact), scaled by the closure of the
rotations under 2 deg only.
"""

from __future__ import annotations

import numpy as np


def contributions(run: str, R: dict) -> list:
    """[(run, first, setting, rotation, photo_err, conversion_err)] from one results.json dict."""
    labels = list(R["settings"])
    first = labels[0]
    net = (R.get("network") or {}).get("settings", {})
    use_net = (R.get("network") or {}).get("space") == "image" and net
    out = []
    for L in labels[1:]:
        if use_net and L in net and net[L].get("err") is not None:
            s = net[L]
            v, pe = s["rotation"], float(np.hypot(s["photo_err"], s.get("other_photo_err", 0.0)))
            ce = s["conversion_err"]
        else:
            s = R["settings"][L]
            if s.get("rotation") is None or s.get("rotation_err") is None:
                continue
            ce = s["budget"].get("Image-to-grid conversion", 0.0)
            v, pe = s["rotation"], float(np.sqrt(max(s["rotation_err"] ** 2 - ce**2, 0.0)))
        if v is None or not np.isfinite(v):
            continue
        out.append(dict(run=run, first=first, setting=L, rotation=float(v), photo_err=float(pe),
                        conversion_err=float(ce), source="network" if use_net and L in net else "direct"))
    return out


def _fit(labels, obs, key_err, floor=1e-4, scale_from=None):
    """Weighted least squares; covariance scaled by chi2/dof (>= 1) of the contributions selected by scale_from
    (default: all)."""
    idx = {L: i for i, L in enumerate(labels[1:])}
    A = np.zeros((len(obs), len(idx)))
    for k, o in enumerate(obs):
        if o["setting"] in idx:
            A[k, idx[o["setting"]]] += 1
        if o["first"] in idx:
            A[k, idx[o["first"]]] -= 1
    y = np.array([o["rotation"] for o in obs])
    w = 1 / np.maximum(np.array([key_err(o) for o in obs]), floor)
    Aw = A * w[:, None]
    phi, *_ = np.linalg.lstsq(Aw, y * w, rcond=None)
    res = y * w - Aw @ phi
    chi2, dof = float(res @ res), len(obs) - len(idx)
    sel = np.array([scale_from(o) for o in obs]) if scale_from else np.ones(len(obs), bool)
    c2 = float(res[sel] @ res[sel])
    d = int(sel.sum()) - (len(idx) if scale_from is None else 0)
    if scale_from is not None:  # degrees of freedom of a subset: its share of the full fit's
        d = int(round(dof * sel.sum() / len(obs)))
    cov = np.linalg.pinv(Aw.T @ Aw) * max(1.0, c2 / d if d > 0 else 1.0)
    val = {labels[0]: 0.0, **{L: float(phi[i]) for L, i in idx.items()}}
    err = {labels[0]: 0.0, **{L: float(np.sqrt(cov[i, i])) for L, i in idx.items()}}
    return val, err, [float(r) for r in res], chi2, dof


def joint(runs: dict, order=None) -> dict:
    """runs: {name: results.json dict}. order: setting labels in display order (the first is the zero); default:
    first appearance. Returns settings {L: rotation, err, photo_err, n_runs}, the contributions with their
    residuals (in units of their full error), chi2, dof, and the settings not connected to the zero."""
    obs = [c for name, R in runs.items() for c in contributions(name, R)]
    seen = order or list(dict.fromkeys(L for R in runs.values() for L in R["settings"]))
    # settings connected to the zero through the contributions
    conn, grow = {seen[0]}, True
    while grow:
        grow = False
        for o in obs:
            a, b = o["first"], o["setting"]
            if (a in conn) != (b in conn):
                conn |= {a, b}
                grow = True
    labels = [L for L in seen if L in conn]
    use = [o for o in obs if o["first"] in conn and o["setting"] in conn]
    if len(labels) < 2:
        return dict(settings={}, contributions=obs, chi2=float("nan"), dof=0,
                    unconnected=[L for L in seen if L not in conn])
    val, err, res, chi2, dof = _fit(labels, use, lambda o: np.hypot(o["photo_err"], o["conversion_err"]))
    # photo-only: what the photos give if the conversion were exact. Its scatter test uses the small rotations only
    # (under 2 deg, where the conversion term is negligible), so a conversion disagreement does not inflate it.
    _, perr, _, chi2p, dofp = _fit(labels, use, lambda o: o["photo_err"], scale_from=lambda o: abs(o["rotation"]) < 2)
    for o, r in zip(use, res):
        o["residual_sigma"] = r
    out = {L: dict(rotation=val[L], err=err[L], photo_err=perr[L],
                   n_runs=len({o["run"] for o in use if L in (o["setting"], o["first"])})) for L in labels}
    return dict(settings=out, contributions=use, chi2=chi2, dof=dof, chi2_photo=chi2p, dof_photo=dofp,
                unconnected=[L for L in seen if L not in conn])
