"""Square-size rule for the site guide (docs/site_guide.md; run: python square_rule.py).

Perspective term of delta vs printed-square side, from a Monte Carlo of the
package's plane fit (rectify._normal_from_lines) with each side's angle error = hypot(print tolerance, edge noise).
Edge noise: sigma_r px rms along the edge, correlated over tau points (2 px apart), inner 80 % of the side.
delta error = offset_px / f_px * sigma(tan tilt) (rad), per axis, added in quadrature."""

import numpy as np
from spectrotation import rectify


def sigma_tilt(side_px, f_px, tilt=(10.0, 5.0), tol_deg=0.02, sig_r=0.2, tau=5.0, n_mc=3000, seed=0):
    rng = np.random.default_rng(seed)
    # a square on a plane tilted by `tilt`, centred 600 px off axis, in normalised camera coords
    tx, ty = np.radians(tilt)
    n = np.array([np.sin(tx), np.sin(ty), -1.0])
    n /= np.linalg.norm(n)
    e1 = np.cross([0, 1, 0], n)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    Z = 4000.0
    c = np.array([600 / f_px * Z, 0, Z])
    h = 0.5 * side_px / f_px * Z
    P = np.array([c + h * (a * e1 + b * e2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    x = P[:, :2] / P[:, 2:]
    lines = [np.cross(np.r_[x[i], 1], np.r_[x[(i + 1) % 4], 1]) for i in range(4)]
    n0 = rectify._normal_from_lines(lines)
    nn = 0.8 * side_px / 2.0 / tau
    ae = sig_r / (0.8 * side_px) * np.sqrt(12 / nn)
    out = []
    for _ in range(n_mc):
        lp = []
        for i in range(4):
            a, b = x[i], x[(i + 1) % 4]
            mid = 0.5 * (a + b)
            d = b - a
            ang = np.arctan2(d[1], d[0]) + rng.normal(0, np.hypot(ae, np.radians(tol_deg)))
            nr = np.array([-np.sin(ang), np.cos(ang)])
            mid = mid + rng.normal(0, sig_r / np.sqrt(nn) / f_px) * nr
            lp.append(np.array([nr[0], nr[1], -nr @ mid]))
        m = rectify._normal_from_lines(lp)
        out.append([m[0] / -m[2] - n0[0] / -n0[2], m[1] / -m[2] - n0[1] / -n0[2]])
    return np.std(np.array(out), 0)


for name, f, pxmm in (("50 mm", 8784.6, 8784.6 / 4000), ("16 mm", 2874.9, 2874.9 / 4000)):
    print(name, f"(4 m from the screen: {pxmm:.2f} px per mm)")
    for side_mm in (150, 200, 300, 400, 600, 800, 1000):
        s = side_mm * pxmm
        st = sigma_tilt(s, f)
        dd = np.degrees(20 / f * np.hypot(*st))
        print(
            f"   square {side_mm:4d} mm = {s:5.0f} px: tilt error {np.degrees(st).round(3)} deg, "
            f"perspective term (string 20 px) {dd:.5f} deg"
        )
