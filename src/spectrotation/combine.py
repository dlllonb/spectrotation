"""Several multiple-image runs (camera positions, cameras) combined into one rotation per setting.

Each run gives its settings' rotations w.r.t. its own first setting (the network values when the run has them, else
the direct ones), so a run i contributes rotation_i(L) = Phi(L) - Phi(first_i) for each of its other settings. The
setting angles Phi (the first setting of the first run = 0) are a weighted least-squares fit to all of them; runs that
share settings tie the camera positions together, no link is made by hand.

Errors: each contribution carries its photo error and its conversion error. Within one run they are correlated, and
the fit uses the full covariance (generalised least squares): every value of a run shares the mean of the run's first
setting (its photo error, from the first setting's own photos), and the conversion is one scale per run (its error
fully correlated across the run's rotations of 2 deg or more, with the sign of each rotation). Between runs (cameras,
camera positions: each its own photos and its own estimate of the screen geometry) they are independent. The fit's
covariance is scaled by chi2/dof when the runs disagree by more than their errors (e.g. two cameras with different
conversion scales), so a disagreement widens the result instead of being averaged away. The photo-only error is the
same fit with photo errors alone (what the photos give if the conversion were exact), scaled by the closure of the
rotations under 2 deg only.

Optional (method_term): a run's single-image rotation (difference of the setting means of the photos' single-image
angles) and its multiple-image rotation estimate the same thing with different geometry sensitivity; the excess of
their difference over their statistical errors is added to the full error (independent per rotation).

Optional (anchors): absolute readings of single settings against an external reference (e.g. the grid angle w.r.t. a
string-bracket chord, one per camera position). They add one parameter, the zero (the absolute angle of the first
setting); an anchor on setting L reads zero + Phi(L), with its own error, independent of the contributions (its shared
photo noise with the run's first-setting mean is small next to a chord error and is neglected). Error components
that two anchors share (the same targets' unknown depth, the same lens's distortion, seen from nearly the same
place) go in each anchor's "common" {component: err}: anchors with the same component are correlated by
err_k * err_l (same sign); the rest of an anchor's error is independent. The fit then gives
each setting's absolute angle with the full covariance of zero and Phi(L), so an anchor reached only through a weak
link carries that link's error, and two anchors that disagree raise chi2 (and the scaled errors).
"""

from __future__ import annotations

import numpy as np

LARGE_DEG = 2.0  # the conversion scale is correlated between a run's rotations from here up (below it the conversion
# error is negligible and small steps, set by photo errors, must not set a camera's scale)


def _single_means(R: dict) -> dict:
    """Per setting: mean single-image angle of its photos (those in the setting mean) and its error (sd / sqrt(n),
    nan for one photo)."""
    out = {}
    for L, s in R["settings"].items():
        v = [R["photos"][n]["single"] for n in (s.get("photos") or []) if n in R.get("photos", {})
             and R["photos"][n].get("single") is not None]
        v = np.array([x for x in v if np.isfinite(x)], float)
        if len(v):
            out[L] = (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"))
    return out


def method_err(R: dict, L: str, rotation: float, photo_err: float) -> float:
    """The excess of |single-image - multiple-image rotation| over their statistical errors (0 if they agree)."""
    m = _single_means(R)
    first = list(R["settings"])[0]
    if L not in m or first not in m:
        return 0.0
    d = (m[L][0] - m[first][0]) - rotation
    st2 = np.nansum([m[L][1] ** 2, m[first][1] ** 2]) + photo_err**2
    return float(np.sqrt(max(d * d - st2, 0.0)))


def contributions(run: str, R: dict, method_term: bool = False) -> list:
    """[(run, first, setting, rotation, photo_err, conversion_err, method_err, ...)] from one results.json dict.
    method_term: add the single vs multiple-image excess (method_err) to the full error."""
    labels = list(R["settings"])
    first = labels[0]
    first_err = _first_err(R)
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
        me = method_err(R, L, float(v), float(pe)) if method_term else 0.0
        out.append(dict(run=run, first=first, setting=L, rotation=float(v), photo_err=float(pe),
                        conversion_err=float(ce), method_err=me, first_err=min(first_err, float(pe)),
                        source="network" if use_net and L in net else "direct"))
    return out


def _first_err(R: dict) -> float:
    """Photo error of the run's first-setting mean (shared by all its rotations): sd of the first setting's photos
    (their multiple-image values) / sqrt(n), from 3 photos up; 0 otherwise (then all of it counts as independent)."""
    first = list(R["settings"])[0]
    names = R["settings"][first].get("photos") or []
    d = [R["photos"][n]["delta"] for n in names if n in R["photos"] and R["photos"][n].get("delta") is not None]
    d = [x for x in d if np.isfinite(x)]
    return float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) >= 3 else 0.0


def _cov(obs, photo_only=False):
    """Covariance of the contributions: within a run the first setting's photo error is common and (unless
    photo_only) the conversion is one scale (fully correlated, with the rotation's sign); runs independent."""
    n = len(obs)
    C = np.zeros((n, n))
    for i, a in enumerate(obs):
        for j, b in enumerate(obs):
            if a["run"] != b["run"]:
                continue
            if i == j:
                C[i, i] = a["photo_err"] ** 2 + (0.0 if photo_only else a["conversion_err"] ** 2
                                                 + a.get("method_err", 0.0) ** 2)
                continue
            c = a.get("first_err", 0.0) * b.get("first_err", 0.0)
            if not photo_only and min(abs(a["rotation"]), abs(b["rotation"])) >= LARGE_DEG:
                c += a["conversion_err"] * b["conversion_err"] * np.sign(a["rotation"]) * np.sign(b["rotation"])
            C[i, j] = c
    return C


def _fit(labels, obs, photo_only=False, floor=1e-4, scale_from=None, anchors=None):
    """Generalised least squares with the covariance of _cov; the result's covariance scaled by chi2/dof (>= 1) of
    the contributions selected by scale_from (default: all). anchors: [{setting, value, err}], with an extra
    parameter (the zero); then also returns the zero and the absolute angles with their errors."""
    anchors = [a for a in (anchors or []) if a["setting"] in labels]
    idx = {L: i for i, L in enumerate(labels[1:])}
    nz = len(idx)  # column of the zero, if anchored
    A = np.zeros((len(obs) + len(anchors), nz + (1 if anchors else 0)))
    for k, o in enumerate(obs):
        if o["setting"] in idx:
            A[k, idx[o["setting"]]] += 1
        if o["first"] in idx:
            A[k, idx[o["first"]]] -= 1
    for k, a in enumerate(anchors, start=len(obs)):
        A[k, nz] = 1
        if a["setting"] in idx:
            A[k, idx[a["setting"]]] += 1
    y = np.array([o["rotation"] for o in obs] + [a["value"] for a in anchors])
    C = np.zeros((len(y), len(y)))
    C[: len(obs), : len(obs)] = _cov(obs, photo_only)
    n0 = len(obs)
    for k, a in enumerate(anchors, start=n0):
        C[k, k] = a["err"] ** 2
        for m, b in enumerate(anchors[: k - n0], start=n0):
            c = sum(e * (b.get("common") or {}).get(g, 0.0) for g, e in (a.get("common") or {}).items())
            C[k, m] = C[m, k] = c
    C += np.eye(len(y)) * floor**2
    Lc = np.linalg.cholesky(C)
    Aw, yw = np.linalg.solve(Lc, A), np.linalg.solve(Lc, y)  # whitened
    phi, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    res_w = yw - Aw @ phi
    chi2, dof = float(res_w @ res_w), len(y) - A.shape[1]
    r = y - A @ phi
    sig = np.sqrt(np.diag(C))
    if scale_from is None:
        c2, d = chi2, dof
    else:  # a subset (independent part only): its share of the degrees of freedom
        sel = np.array([scale_from(o) for o in obs] + [False] * len(anchors))
        c2, d = float(np.sum((r[sel] / sig[sel]) ** 2)), int(round(dof * sel.sum() / len(y)))
    cov = np.linalg.pinv(Aw.T @ Aw) * max(1.0, c2 / d if d > 0 else 1.0)
    val = {labels[0]: 0.0, **{L: float(phi[i]) for L, i in idx.items()}}
    err = {labels[0]: 0.0, **{L: float(np.sqrt(cov[i, i])) for L, i in idx.items()}}
    out = (val, err, [float(x) for x in r / sig], chi2, dof)
    if not anchors:
        return out
    absolute = {}
    for L in labels:
        g = np.zeros(A.shape[1])
        g[nz] = 1
        if L in idx:
            g[idx[L]] = 1
        absolute[L] = dict(angle=float(g @ phi), err=float(np.sqrt(g @ cov @ g)))
    zero = dict(value=float(phi[nz]), err=float(np.sqrt(cov[nz, nz])))
    return out + (absolute, zero)


def joint(runs: dict, order=None, method_term: bool = False, anchors=None) -> dict:
    """runs: {name: results.json dict}. order: setting labels in display order (the first is the zero); default:
    first appearance. Returns settings {L: rotation, err, photo_err, n_runs}, the contributions with their
    residuals (in units of their full error), chi2, dof, and the settings not connected to the zero.
    anchors: [{name, setting, value, err, common (optional)}] absolute readings (module docstring); then the
    rotations are from the fit with the anchors, and the result also has absolute {L: angle, err}, zero
    {value, err} and the anchors with their residuals (in units of their error)."""
    obs = [c for name, R in runs.items() for c in contributions(name, R, method_term)]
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
    anc = [dict(a) for a in (anchors or []) if a["setting"] in labels]
    fit = _fit(labels, use, anchors=anc)
    val, err, res, chi2, dof = fit[:5]
    # photo-only: what the photos give if the conversion were exact. Its scatter test uses the small rotations only
    # (under 2 deg, where the conversion term is negligible), so a conversion disagreement does not inflate it.
    _, perr, _, chi2p, dofp = _fit(labels, use, photo_only=True, scale_from=lambda o: abs(o["rotation"]) < 2)
    for o, r in zip(use + anc, res):
        o["residual_sigma"] = r
    out = {L: dict(rotation=val[L], err=err[L], photo_err=perr[L],
                   n_runs=len({o["run"] for o in use if L in (o["setting"], o["first"])})) for L in labels}
    J = dict(settings=out, contributions=use, chi2=chi2, dof=dof, chi2_photo=chi2p, dof_photo=dofp,
             unconnected=[L for L in seen if L not in conn])
    if anc:
        J.update(absolute=fit[5], zero=fit[6], anchors=anc)
    return J
