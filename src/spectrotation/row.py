"""The diffraction row in one photo: spot centroids along a marked line, and the zero order (the beam's glare).

Seed: two marked points, the zero order and any point far along the row (marks.json). A band of +-30 px is sampled
along that line; the laser colour excess (e.g. G - (R + B)/2) is background-subtracted per position; peaks of the
along-row profile are the spots, each measured as an intensity-weighted centroid above a local floor. The line is
re-centred on the spots once. Spots far off a quadratic through the others (6 x robust rms) are marked not good.
Order numbers are assigned later, by the conical fit (conical.py), counted from the glare.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

HALF = 30  # band half-width across the row (px)
CLIP = 250


@dataclass
class Row:
    xy: np.ndarray  # (n, 2) spot centroids, full-frame px
    flux: np.ndarray
    sat: np.ndarray  # saturated pixels per spot
    sig: np.ndarray  # (n, 2) spot rms size along / across (px)
    good: np.ndarray  # bool
    spacing: float  # typical spot spacing (px)
    glare: np.ndarray  # zero-order centre (px)
    glare_nsat: int  # saturated pixels in the glare centroid (0: no saturated glare, the brightest point is used)
    direction: np.ndarray  # unit vector along the row (px frame)
    notes: list = field(default_factory=list)


def _band(img, c, d, ts, ss, order=1):
    nrm = np.array([-d[1], d[0]])
    P = c[None, None, :] + ts[:, None, None] * d + ss[None, :, None] * nrm
    return ndi.map_coordinates(img, [P[..., 1].ravel(), P[..., 0].ravel()], order=order, cval=np.nan).reshape(
        len(ts), len(ss)
    )


def _spots(ts, ss, B, G):
    bg = np.nanmedian(np.concatenate([B[:, :6], B[:, -6:]], 1), 1)
    R = B - bg[:, None]
    mid = slice(len(ss) // 2 - 12, len(ss) // 2 + 13)
    prof = np.nansum(np.clip(R[:, mid], 0, None), 1)
    prof_s = ndi.gaussian_filter1d(prof, 2)
    base = ndi.minimum_filter1d(ndi.median_filter(prof_s, 61), 61)
    hp = prof_s - base
    noise = 1.4826 * np.median(np.abs(hp - np.median(hp))) + 1e-6
    # spacing: the first strong maximum of the autocorrelation (not 2x the spacing when every other order is weak)
    h0 = np.clip(hp - np.median(hp), 0, None)
    ac = np.correlate(h0, h0, "full")[len(h0) - 1 :]
    acp, _ = find_peaks(ac[:400])
    acp = acp[acp >= 20]
    if len(acp) == 0:
        return [], 0.0
    lag = float(acp[np.argmax(ac[acp] >= 0.5 * ac[acp].max())])
    pk, _ = find_peaks(prof_s, distance=max(int(0.6 * lag), 8), height=base + 6 * noise)
    keep = list(pk)
    changed = True
    while changed:
        changed = False
        for i in range(len(keep) - 1):
            if keep[i + 1] - keep[i] < 0.6 * lag:
                keep.pop(i if prof_s[keep[i]] < prof_s[keep[i + 1]] else i + 1)
                changed = True
                break
    out = []
    w = max(int(0.3 * lag), 6)
    for p in keep:
        lo, hi = max(p - w, 0), min(p + w + 1, len(ts))
        sub = R[lo:hi]
        if np.isnan(sub).any():
            continue
        floor = np.percentile(sub, 50)
        noise_px = 1.4826 * np.median(np.abs(sub - floor))
        wgt = np.clip(sub - floor - 3 * noise_px, 0, None)
        tot = wgt.sum()
        if tot <= 0:
            continue
        tt, sg = np.meshgrid(ts[lo:hi], ss, indexing="ij")
        tc, sc = (wgt * tt).sum() / tot, (wgt * sg).sum() / tot
        out.append(
            dict(
                t=tc,
                s=sc,
                flux=tot,
                sat=int((G[lo:hi] >= CLIP).sum()),
                sig_t=np.sqrt((wgt * (tt - tc) ** 2).sum() / tot),
                sig_s=np.sqrt((wgt * (sg - sc) ** 2).sum() / tot),
            )
        )
    return out, lag


def _glare(G, c, d, near):
    """Centroid of the saturated glare near `near` (px); falls back to the brightest smoothed point on the row."""
    n = np.array([-d[1], d[0]])
    t_near = float((np.asarray(near) - c) @ d)
    ts = np.arange(t_near - 400, t_near + 400, 2.0)
    ss = np.arange(-12, 13, 1.0)
    prof = np.nan_to_num(_band(G, c, d, ts, ss).mean(1))
    t0 = ts[np.argmax(ndi.gaussian_filter1d(prof, 25))]
    p0 = c + t0 * d
    y0, x0 = int(round(p0[1])), int(round(p0[0]))
    win = G[max(y0 - 60, 0) : y0 + 61, max(x0 - 60, 0) : x0 + 61]
    Y, X = np.mgrid[max(y0 - 60, 0) - y0 : min(y0 + 61, G.shape[0]) - y0, max(x0 - 60, 0) - x0 : min(x0 + 61, G.shape[1]) - x0]
    m = (win >= CLIP) & (X**2 + Y**2 <= 60**2)
    if m.sum() < 10:
        return p0, 0
    return np.array([x0 + X[m].mean(), y0 + Y[m].mean()]), int(m.sum())


def measure_row(photo, zero_order, row_point, laser="green") -> Row:
    """Spots along the row through the marked zero order and row point (full-frame px) in one photo (io.Photo)."""
    E = photo.laser(laser)
    G = photo.rgb[..., {"green": 1, "red": 0, "blue": 2}[laser]]
    H, W = E.shape
    c = np.asarray(zero_order, float)
    d = np.asarray(row_point, float) - c
    d /= np.linalg.norm(d)
    notes = []
    for it in range(2):
        ts = np.arange(-9000, 9000, 1.0)
        xy = c[None, :] + ts[:, None] * d
        inside = (xy[:, 0] > 5) & (xy[:, 0] < W - 5) & (xy[:, 1] > 5) & (xy[:, 1] < H - 5)
        ts = ts[inside]
        ss = np.arange(-HALF, HALF + 1, 1.0)
        B = _band(E, c, d, ts, ss)
        sp, lag = _spots(ts, ss, B, _band(G, c, d, ts, ss, order=0))
        if len(sp) < 8:
            raise RuntimeError(f"{photo.name}: only {len(sp)} spots found along the marked row; check the marks")
        t = np.array([q["t"] for q in sp])
        s = np.array([q["s"] for q in sp])
        w = np.sqrt([q["flux"] for q in sp])
        if it == 0:  # move the line onto the spots (offset and slope), then measure once more
            a0, a1 = np.polynomial.polynomial.polyfit(t, s, 1, w=w)
            nrm = np.array([-d[1], d[0]])
            c = c + a0 * nrm
            ang = np.arctan(a1)
            d = np.array([np.cos(ang) * d[0] - np.sin(ang) * d[1], np.sin(ang) * d[0] + np.cos(ang) * d[1]])
    nrm = np.array([-d[1], d[0]])
    xy = c[None, :] + t[:, None] * d + s[:, None] * nrm
    q = np.polynomial.polynomial.polyfit(t / 1000.0, s, 2, w=w)
    r = s - np.polynomial.polynomial.polyval(t / 1000.0, q)
    rr = 1.4826 * np.median(np.abs(r - np.median(r)))
    good = np.abs(r) < max(6 * rr, 1.0)
    if (~good).any():
        notes.append(f"{int((~good).sum())} spots off the row (> 6 x robust rms), not used")
    glare, nsat = _glare(G, c, d, zero_order)
    if nsat == 0:
        notes.append("no saturated glare at the zero order: the brightest point on the row is used")
    return Row(
        xy=xy,
        flux=np.array([q_["flux"] for q_ in sp]),
        sat=np.array([q_["sat"] for q_ in sp]),
        sig=np.array([[q_["sig_t"], q_["sig_s"]] for q_ in sp]),
        good=good,
        spacing=lag,
        glare=glare,
        glare_nsat=nsat,
        direction=d,
        notes=notes,
    )
