"""The row straightened by its own physics, and the string's angle to the wire normal (in the face-on view).

Unless the beam lies exactly in the plane perpendicular to the wires (beam tilt psi = 0), the diffraction orders lie
on a cone and the row on the screen is slightly curved; a straight line through the spots is then NOT the wire
direction's normal. Every diffracted ray obeys k.w = sin(psi), so on the screen, with t along the row and s across it:
    along:   t_n = t_f + R0 tan(theta_n - theta_f),   sin(theta_n) = sigma + n q
    across:  s_n = a + b t_n + S rho_n,                rho_n = sqrt(R0^2 + (t_n - t_f)^2)
(t_f, R0: foot of and distance to the perpendicular from the grid; sigma: sine of the incidence; q = lambda / period;
S ~ sin psi). The line s = a + b t is where the plane perpendicular to the wires meets the screen: the wire normal,
the reference the string is compared with. Order n = 0 is the beam's glare (row.py), which anchors the fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

NOT_ORDER = 9999
Q_NOMINAL = 0.0258  # lambda / period measured on 12-17 (532 nm / 20.6 um); only a starting value


@dataclass
class RowFit:
    e: np.ndarray  # unit vector along the row (face-on px frame)
    n: np.ndarray  # unit vector across it, n = (-e_y, e_x)
    origin: np.ndarray  # the glare (n = 0), face-on px
    params: np.ndarray  # along: t_f, R0, sigma, theta_f, q
    across: np.ndarray  # a, b, S
    orders: np.ndarray  # per spot (NOT_ORDER: not an order)
    t: np.ndarray  # spots along (relative to the glare)
    s: np.ndarray  # spots across
    rms_along: float
    rms_across: float
    across_inv: np.ndarray  # (A^T A)^-1 of the across fit: for the static-texture error

    @property
    def psi_deg(self) -> float:
        """Beam tilt out of the plane perpendicular to the wires (deg; from the across curvature)."""
        return float(np.degrees(np.arcsin(np.clip(self.across[2], -1, 1))))

    def frame(self, P):
        """Face-on px -> (t, s) in this fit's frame (t relative to the glare)."""
        Q = np.atleast_2d(P) - self.origin
        return Q @ self.e, Q @ self.n

    def model_s(self, t):
        """The fitted row curve s(t) (t relative to the glare)."""
        rho = np.sqrt(self.params[1] ** 2 + (t - self.params[0]) ** 2)
        return self.across[0] + self.across[1] * t + self.across[2] * rho


def along_model(p, n):
    tf, R0, sig, thf, q = p
    return tf + R0 * np.tan(np.arcsin(np.clip(sig + n * q, -0.999, 0.999)) - thf)


def _walk_orders(t, sp, skip=0.0):
    """Integer orders, walking outward from the glare (t = 0) on each side: each gap is divided by the spacing
    extrapolated (quadratic in order) from the spots already numbered on that side. skip > 0: the walk starts at the
    first spot beyond `skip` px (numbered from its distance), and spots closer to the glare are left unnumbered (a
    large glare's halo makes false and merged spots there; 12-17 50c, 50e)."""
    n = np.zeros(len(t), int)
    for sg in (1, -1):
        idx = np.where(sg * t > skip)[0]
        idx = idx[np.argsort(sg * t[idx])]
        n[np.where((sg * t > 0) & (sg * t <= skip))[0]] = NOT_ORDER
        if skip > 0 and len(idx):
            k0 = max(1, int(np.round(sg * t[idx[0]] / sp)))
            pos, ords = [sg * t[idx[0]] - k0 * sp], [0]  # a virtual zero k0 spacings in
        else:
            pos, ords = [0.0], [0]
        for i in idx:
            gap = sg * t[i] - pos[-1]
            if len(ords) >= 4:
                c = np.polyfit(np.array(ords[1:]), np.array(pos[1:]), 2)
                spc = np.polyval(c, ords[-1] + 1) - np.polyval(c, ords[-1])
            else:
                spc = sp
            if gap / spc < 0.5:  # not at an order position (glare artefact, double detection)
                n[i] = NOT_ORDER
                continue
            ords.append(ords[-1] + max(1, int(np.round(gap / spc))))
            pos.append(sg * t[i])
            n[i] = sg * ords[-1]
    return n


def _assign(pp, t):
    tf, R0, sig, thf, q = pp
    return np.round((np.sin(np.arctan((t - tf) / R0) + thf) - sig) / q).astype(int)


def _renumber(p, n, rms, t, ok, sp, qn, fit, stages, skip_sp=2.5):
    """Other numberings of the orders, for a photo on its own (12-17 50c-e: a large glare makes false and merged
    spots near the zero order, a spot there pulled outward by its halo puts a whole side off by one; a screen turned
    to the beam makes the symmetric start stall). Each side is walked from beyond `skip_sp` spacings, with offsets
    -1, 0, +1 per side, from several tilted starts; the numbering with the lowest rms on those spots is kept if it
    beats the plain walk there, and spots nearer the glare are re-admitted where they sit on an order."""
    outer = np.abs(t) > skip_sp * sp
    if outer.sum() < 8 or not ((t > 0) & outer).any() or not ((t < 0) & outer).any():
        return p, n, rms, ok, t
    w = _walk_orders(t, sp, skip=skip_sp * sp)
    use = outer & (w != NOT_ORDER)

    def rms_on(pp, nn):
        return float(np.sqrt(np.mean((along_model(pp, nn) - t[use]) ** 2)))

    best = (rms_on(p, n[use]), None)
    if best[0] < 0.02 * sp:  # the walk already fits (orders numbered right): nothing to search
        return p, n, rms, ok, t
    for dpos in (-1, 0, 1):
        for dneg in (-1, 0, 1):
            nn = w[use] + np.where(t[use] > 0, dpos, -dneg)
            if np.any((nn == 0) | (np.sign(nn) != np.sign(t[use]))):
                continue
            for thf in np.radians([0, -10, 10, -20, 20]):
                p0 = np.array([0.0, sp / qn, np.sin(thf), thf, qn])
                cp = p0
                for free in stages:
                    cp, _, crms = fit(cp, nn, free, t[use])
                # (a shift of every order by one is exactly degenerate with sigma: such a candidate can tie, not win)
                if cp[1] > 0 and abs(cp[4] / qn - 1) < 0.5 and crms < best[0] - 1e-6:
                    best = (crms, cp)
    if best[1] is None:
        return p, n, rms, ok, t
    cp = best[1]
    na = _assign(cp, t)
    local = np.abs(along_model(cp, na + 0.5) - along_model(cp, na - 0.5))
    on = np.abs(along_model(cp, na) - t) < 0.25 * local
    on &= ~((np.abs(t) <= skip_sp * sp) & (np.abs(along_model(cp, na) - t) >= 0.15 * local))  # inner: stricter
    ok = ok.copy()
    ok[np.where(ok)[0][~on]] = False
    cp, na = _recentre(cp, na)
    return cp, na[on], best[0], ok, t[on]


def _recentre(p, n):
    """Renumber so that order 0 is the one nearest the glare (t = 0). Shifting every order by m with sigma -> sigma
    + m q leaves the model unchanged: only the labels move. (A large glare's centroid can sit 0.4 spacings from the
    zero order: 12-17 50c.)"""
    q = p[4]
    m = min(range(-5, 6), key=lambda k: abs(along_model(np.r_[p[:2], p[2] + k * q, p[3:]], np.array([0]))[0]))
    if m == 0:
        return p, n
    return np.r_[p[:2], p[2] + m * q, p[3:]], np.where(n == NOT_ORDER, n, n - m)


def _fit_along(t, q_fixed=None, p_start=None, max_order=None):
    """Along-row fit. Orders: walked out from the glare, or (p_start given: the burst's median geometry) assigned
    from that model, so that every photo of a burst is numbered the same way."""
    qn = Q_NOMINAL if q_fixed is None else q_fixed
    ts = np.sort(t)
    sp = (
        np.median(np.abs(np.diff(ts)[np.abs(ts[1:]) < 800])) if (np.abs(ts) < 800).sum() > 3 else np.median(np.diff(ts))
    )
    t_all = t
    if p_start is None:
        n = _walk_orders(t, sp)
        p = np.array([0.0, sp / qn, 0.0, 0.0, qn])
    else:
        p = np.array(p_start, float)
        if q_fixed is not None:
            p[4] = q_fixed
        n = _assign(p, t)
        n = np.where(np.abs(along_model(p, n) - t) < 0.3 * sp, n, NOT_ORDER)
    ok = n != NOT_ORDER
    t, n = t[ok], n[ok]
    scale = np.array([100, 1000, 0.01, 0.01, 0.001])

    def fit(pp, nn, free, tt=None):
        tt = t if tt is None else tt

        def fun(x):
            q_ = pp.copy()
            q_[free] = x
            return along_model(q_, nn) - tt

        rr = least_squares(fun, pp[free], x_scale=scale[free])
        q_ = pp.copy()
        q_[free] = rr.x
        return q_, rr, float(np.sqrt(np.mean((along_model(q_, nn) - tt) ** 2)))

    stages = [[0, 1, 2, 3] + ([] if q_fixed is not None else [4])]
    if p_start is None:
        stages = [[0, 1]] + stages

    def run(p, n):
        for free in stages:
            p, res, rms = fit(p, n, free)
            for _ in range(6 if p_start is None else 0):  # re-label from the model; keep only if the rms drops
                n_new = _assign(p, t)
                if (n_new == n).all():
                    break
                p2, res2, rms2 = fit(p, n_new, free)
                if rms2 >= rms:
                    break
                p, res, rms, n = p2, res2, rms2, n_new
        return p, res, rms, n

    p, res, rms, n = run(p, n)
    if p_start is None:
        p, n, rms, ok, t = _renumber(p, n, rms, t, ok, sp, qn, fit, stages)
    if max_order is not None:  # the numbering is settled on every spot first, then the outer orders are left out
        inner = np.abs(n) <= max_order
        ok[np.where(ok)[0][~inner]] = False
        t, n = t[inner], n[inner]
        p, res, rms = fit(p, n, stages[-1])
    r = along_model(p, n) - t
    far = np.abs(r) > 0.25 * sp
    if far.sum() > max(3, 0.1 * len(t)):
        raise RuntimeError(f"conical fit failed: {far.sum()} of {len(t)} spots off the model by > 1/4 spacing")
    if far.any():
        ok[np.where(ok)[0][far]] = False
        t, n = t[~far], n[~far]
        p, res, rms = fit(p, n, stages[-1])
    full = np.full(len(t_all), NOT_ORDER)
    full[np.where(ok)[0]] = n
    return p, full, rms


def fit_row(spots_xy, glare_xy, q_fixed=None, max_order=None, p_start=None) -> RowFit:
    """Conical fit to the spots of one photo in the face-on view (px). max_order: use only |n| <= max_order.
    p_start: along parameters of the burst (numbers the orders the same way in every photo)."""
    P = np.asarray(spots_xy, float)
    m0 = P.mean(0)
    e = np.linalg.svd(P - m0)[2][0]
    # along the row's dominant image direction (a row running down a portrait photo: e points down), so that the
    # across direction n, and the sign of psi, do not flip with a slight lean of the row between views
    e = e if e[np.argmax(np.abs(e))] > 0 else -e
    nv = np.array([-e[1], e[0]])
    g = np.asarray(glare_xy, float)
    T, S = (P - g) @ e, (P - g) @ nv
    p, orders, rms_t = _fit_along(T, q_fixed, p_start, max_order)
    use = orders != NOT_ORDER
    tf, R0 = p[0], p[1]
    rho = np.sqrt(R0**2 + (T[use] - tf) ** 2)
    A = np.c_[np.ones(use.sum()), T[use], rho]
    ca, *_ = np.linalg.lstsq(A, S[use], rcond=None)
    rs = S[use] - A @ ca
    return RowFit(
        e=e,
        n=nv,
        origin=g,
        params=p,
        across=ca,
        orders=np.where(use, orders, NOT_ORDER),
        t=T,
        s=S,
        rms_along=rms_t,
        rms_across=float(np.std(rs)),
        across_inv=np.linalg.pinv(A.T @ A),
    )


def string_angle(fit: RowFit, string_xy) -> dict:
    """The string vs the wire normal (deg), counterclockwise as seen from the camera, and vs the row's chord over the
    string's own span (for comparison; their difference is the chord's conical bias)."""
    t, s = fit.frame(string_xy)
    sl = np.polyfit(t, s, 1)[0]
    chord = np.polyfit(t, fit.model_s(t), 1)[0]
    # (t, s) is a right-handed image frame with y down: a positive slope turns clockwise on screen as seen by the camera
    return dict(
        vs_wire_normal=-float(np.degrees(np.arctan(sl) - np.arctan(fit.across[1]))),
        vs_chord=-float(np.degrees(np.arctan(sl) - np.arctan(chord))),
        offset_px=float(np.mean(s - fit.model_s(t))),
        span_px=[float(t.min()), float(t.max())],
    )
