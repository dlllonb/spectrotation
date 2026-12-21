"""The string in one photo, and the burst-consensus gate.

Trace: along the marked string line, chunks of 30 px; per chunk and colour channel (R, G, B) the mean profile across
the line (0.25 px steps, +-SW px) is fitted with a line + Gaussian (s0 free, width 0.6-4 px). A chunk is kept when the
Gaussian amplitude is > 5 sigma. Positions where a laser spot lies in the profile window are skipped. A robust
straight line through the chunks gives the photo's string line.

Gate (burst): the camera and the string do not move within a burst, so in every photo the string lies within a
fraction of a pixel of the burst's consensus line (the median of the per-photo lines, per channel). Chunks more than
GATE px off the consensus, or of the other sign (a glint on a dark string), are dropped and the line refitted with one
3-sigma clip. This removes single-photo tracer failures (on 12-17, two of 30 traces) without hand masking.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import curve_fit

CH = 30  # chunk length along the string (px)
SW = 14.0  # profile half-width (px)
GATE = 2.5  # burst gate (px); string sigma ~1.2 px, photo-to-photo offsets ~0.3 px on 12-17


@dataclass
class Trace:
    """Per channel: chunk positions along (t) and across (s) the seed line; amplitude A (< 0: dark string)."""

    c: np.ndarray  # seed point (px)
    d: np.ndarray  # seed direction (unit)
    ch: dict  # channel -> dict(t, s, err, A)


def _model(s, b0, b1, A, s0, sig):
    return b0 + b1 * s + A * np.exp(-0.5 * ((s - s0) / sig) ** 2)


def _fit_chunk(ss, p, lim):
    best = None
    hp = p - np.polyval(np.polyfit(ss, p, 1), ss)
    for sign in (-1, 1):
        i = int(np.argmax(sign * hp * (np.abs(ss) <= lim)))
        try:
            popt, pcov = curve_fit(
                _model,
                ss,
                p,
                p0=[np.median(p), 0.0, hp[i], ss[i], 1.5],
                bounds=([-np.inf, -np.inf, -np.inf, -lim, 0.6], [np.inf, np.inf, np.inf, lim, 4.0]),
                maxfev=4000,
            )
        except Exception:  # noqa: BLE001 - a failed chunk fit is just skipped
            continue
        chi = np.sum((p - _model(ss, *popt)) ** 2)
        if best is None or chi < best[2]:
            best = (popt, pcov, chi)
    if best is None:
        return None
    popt, pcov, _ = best
    err = np.sqrt(np.clip(np.diag(pcov), 0, None))
    return dict(s0=popt[3], s0_err=err[3], A=popt[2], A_err=err[2])


def trace(photo, p0, p1, spots_xy=None, spot_r=10.0, sw=SW) -> Trace:
    """Trace the string near the marked line p0 -> p1 (full-frame px) in one photo (io.Photo). spot_r: mask radius
    along the line around each spot (one number or one per spot)."""
    c = np.asarray(p0, float)
    d = np.asarray(p1, float) - c
    d /= np.linalg.norm(d)
    nrm = np.array([-d[1], d[0]])
    H, W = photo.rgb.shape[:2]
    ts_all = np.arange(-9000, 9000, 1.0)
    xy = c[None, :] + ts_all[:, None] * d
    ok = (xy[:, 0] > sw + 6) & (xy[:, 0] < W - sw - 6) & (xy[:, 1] > sw + 6) & (xy[:, 1] < H - sw - 6)
    ts_all = ts_all[ok]
    ss = np.arange(-sw, sw + 0.01, 0.25)
    lim = sw - 2.0
    if spots_xy is not None and len(spots_xy):
        sp = np.asarray(spots_xy, float) - c
        sp_t, sp_s = sp @ d, sp @ nrm
        sp_r = np.broadcast_to(np.asarray(spot_r, float), sp_t.shape)
        near = np.abs(sp_s) < sw + sp_r  # only spots whose halo reaches the profile window
        sp_t, sp_r = sp_t[near], sp_r[near]
    else:
        sp_t, sp_r = np.array([]), np.array([])
    out = {}
    for name, k in (("R", 0), ("G", 1), ("B", 2)):
        img = photo.rgb[..., k]
        T, S, E, A = [], [], [], []
        for t0 in np.arange(ts_all[0], ts_all[-1] - CH, CH):
            ts = np.arange(t0, t0 + CH, 1.0)
            if len(sp_t):
                ts = ts[(np.abs(ts[:, None] - sp_t[None, :]) > sp_r[None, :]).all(1)]
                if len(ts) < 0.6 * CH:
                    continue
            P = c[None, None, :] + ts[:, None, None] * d + ss[None, :, None] * nrm
            B = ndi.map_coordinates(img, [P[..., 1].ravel(), P[..., 0].ravel()], order=1, cval=np.nan)
            B = B.reshape(len(ts), len(ss))
            if np.isnan(B).any():
                continue
            f = _fit_chunk(ss, B.mean(0), lim)
            if f is None or abs(f["A"]) < 5 * max(f["A_err"], 1e-9) or f["s0_err"] > 2:
                continue
            T.append(ts.mean())
            S.append(f["s0"])
            E.append(f["s0_err"])
            A.append(f["A"])
        out[name] = dict(t=np.array(T), s=np.array(S), err=np.array(E), A=np.array(A))
    return Trace(c=c, d=d, ch=out)


def _robust_line(t, s, k=4.0):
    m = np.isfinite(s)
    for _ in range(6):
        if m.sum() < 4:
            return None, m
        coef = np.polyfit(t[m] / 1000.0, s[m], 1)
        r = s - np.polyval(coef, t / 1000.0)
        sig = 1.4826 * np.median(np.abs(r[m]))
        m_new = np.isfinite(s) & (np.abs(r) < max(k * sig, 0.3))
        if (m_new == m).all():
            break
        m = m_new
    return np.polyfit(t[m] / 1000.0, s[m], 1), m


def gate(traces: list[Trace], gate_px=GATE) -> list[dict]:
    """Burst-consensus gate. Returns per photo {channel: (n, 2) px points kept} (channels with too few chunks left
    out), plus per channel the consensus sign under key '_sign'."""
    lines, sign = {}, {}
    for chn in "RGB":
        co, sg = [], []
        for tr in traces:
            e = tr.ch[chn]
            if len(e["t"]) < 8:
                continue
            sgn = np.sign(np.median(e["A"]))
            m = np.sign(e["A"]) == sgn
            coef, _ = _robust_line(e["t"][m], e["s"][m])
            if coef is not None:
                co.append(coef)
                sg.append(sgn)
        if co:
            lines[chn] = np.median(np.array(co), 0)
            sign[chn] = float(np.sign(np.sum(sg)) or -1.0)
    out = []
    for tr in traces:
        nrm = np.array([-tr.d[1], tr.d[0]])
        rec = {"_sign": sign}
        for chn, cons in lines.items():
            e = tr.ch[chn]
            if len(e["t"]) < 8:
                continue
            t, s, A = e["t"], e["s"], e["A"]
            m = (np.sign(A) == sign[chn]) & (np.abs(s - np.polyval(cons, t / 1000.0)) < gate_px)
            for _ in range(2):
                if m.sum() < 8:
                    break
                cf = np.polyfit(t[m] / 1000.0, s[m], 1)
                r = s - np.polyval(cf, t / 1000.0)
                m = m & (np.abs(r) < 3 * np.std(r[m], ddof=2))
            if m.sum() < 8:
                continue
            rec[chn] = tr.c[None, :] + t[m][:, None] * tr.d + s[m][:, None] * nrm
        out.append(rec)
    return out
