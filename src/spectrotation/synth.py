"""A synthetic site measurement with a known answer: for the tests, and to try the commands without photos.

The scene (FARO frame, mm, z up): a grid with known wire angle and a beam slightly out of the plane perpendicular to
the wires (so the row is curved, as in real set-ups), a screen 4 m away, the diffraction spots from the vector
grating equation, a string on the screen beside the row at a known angle to the wire normal, a printed square, and a
camera (with lens distortion) off square to the screen. `make_burst` renders photos (PNG) and writes the marks, the
camera and the FARO points, plus the true answers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .camera import Camera

UP = np.array([0.0, 0.0, 1.0])


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _rot(axis, deg):
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(np.radians(deg) * _unit(axis)).as_matrix()


@dataclass
class Scene:
    wire_deg: float = 0.30  # wires above horizontal, looking along the beam (right end up: +)
    delta_deg: float = 0.020  # string vs wire normal, counterclockwise as seen from the camera
    psi_deg: float = 0.10  # beam tilt out of the plane perpendicular to the wires
    q: float = 0.0258  # wavelength / period
    grid_yaw_deg: float = 1.5  # grid normal turned about z from the beam
    grid_lean_deg: float = 0.8
    screen_dist_mm: float = 4000.0
    screen_yaw_deg: float = 2.0
    screen_lean_deg: float = 0.5
    string_offset_mm: float = 25.0
    camera_off_deg: tuple = (8.0, 4.0)  # camera turned off square to the screen (about up, about right)
    camera_dist_mm: float = 3200.0
    f_px: float = 4000.0
    k1: float = 0.04
    size: tuple = (2400, 3600)  # (width, height); portrait, the row runs up and down
    orders: int = 30
    square_mm: float = 300.0  # side of the printed square
    spot_gain: float = 1.0  # spot brightness (2 and up: more spots saturate)
    grid_centre: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1200.0]))

    def build(self):
        g0 = self.grid_centre
        beam0 = np.array([0.0, 1.0, 0.0])
        n_grid = _rot(UP, self.grid_yaw_deg) @ _rot([1, 0, 0], self.grid_lean_deg) @ beam0  # toward the screen
        right = _unit(np.cross(n_grid, UP))
        up_in = np.cross(right, n_grid)
        w = np.cos(np.radians(self.wire_deg)) * right + np.sin(np.radians(self.wire_deg)) * up_in
        ghat = _unit(np.cross(n_grid, w))  # grating vector (in plane, perpendicular to the wires)
        # beam: in the plane (ghat, n_grid) turned by psi toward w, plus a small incidence about w
        k_in = _unit(
            np.cos(np.radians(self.psi_deg)) * _unit(n_grid + 0.03 * ghat) + np.sin(np.radians(self.psi_deg)) * w
        )
        s0 = g0 + self.screen_dist_mm * beam0
        n_scr = _rot(UP, self.screen_yaw_deg) @ _rot([1, 0, 0], self.screen_lean_deg) @ (-beam0)  # toward the grid
        spots = {}
        kt = k_in - (k_in @ n_grid) * n_grid
        for m in range(-self.orders, self.orders + 1):
            v = kt + m * self.q * ghat
            if v @ v >= 1:
                continue
            k = v + np.sqrt(1 - v @ v) * n_grid
            lam = ((s0 - g0) @ n_scr) / (k @ n_scr)
            spots[m] = g0 + lam * k
        zero = spots[0]
        u_wn = _unit(np.cross(n_scr, w))  # the wire normal on the screen
        if u_wn @ UP < 0:
            u_wn = -u_wn
        u_s = _rot(n_scr, self.delta_deg) @ u_wn  # camera counterclockwise = about the normal toward it
        across = _unit(np.cross(n_scr, u_s))
        mid = zero + self.string_offset_mm * across
        mid = mid - ((mid - g0) @ u_s) * u_s  # hung as the site guide says: both ends equally far from the beam spot
        L = 1600.0
        string = np.array([mid - L * u_s, mid + L * u_s])
        sq_c = zero - 300.0 * across + 600 * u_wn
        a1, a2 = u_wn, _unit(np.cross(n_scr, u_wn))
        square = np.array(
            [sq_c + 0.5 * self.square_mm * (sa * a2 + sb * a1) for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        )
        # camera: in front of the screen, turned off square
        look = -n_scr
        R_off = _rot(UP, self.camera_off_deg[0]) @ _rot(_unit(np.cross(look, UP)), self.camera_off_deg[1])
        look = R_off @ look
        cpos = zero - self.camera_dist_mm * look
        z = _unit(look)
        x = _unit(np.cross(z, -UP))  # this camera is rolled 180 deg (up on the screen is down in the photo); delta does
        # not depend on the roll (tested by turning the photos), the sign of psi does (only its size is used)
        y = np.cross(z, x)
        Rc = np.array([x, y, z])
        smr = np.array(
            [g0 + 30 * n_grid + 250 * (ca * right + cb * up_in) for ca, cb in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
        )
        return dict(
            n_grid=n_grid,
            w=w,
            n_scr=n_scr,
            spots=spots,
            string=string,
            square=square,
            cpos=cpos,
            Rc=Rc,
            u_wn=u_wn,
            smr=smr,
            screen_pts=np.vstack([square, string]),
            right=right,
        )

    def camera(self):
        return Camera(f_px=self.f_px, k1=self.k1, name="synthetic")

    def project(self, sc, P):
        X = (np.atleast_2d(P) - sc["cpos"]) @ sc["Rc"].T
        return self.camera().distort(X[:, :2] / X[:, 2:3], self.size)


SQUARE_SS = 8  # sub-samples per pixel side for the printed square (2 left an aliased staircase on edges near the
# pixel rows that biased the face-on perspective by 0.5 deg of tilt; 12-21)


def render(scene: Scene, sc, rng, spot_sigma=3.5, string_sigma=1.3, mode="both") -> np.ndarray:
    """mode: 'both' (spots, string and square in one photo), 'dark' (room dark: spots only) or 'lit' (room lit:
    string and square, the spots fainter on the brighter screen) or 'nostring' ('both' with the string removed)."""
    W, H = scene.size
    if mode == "dark":
        img = np.full((H, W, 3), 6.0) + rng.normal(0, 1.5, (H, W, 3))
        _spots_into(img, scene, sc, spot_sigma, 1.0)
        return np.clip(img, 0, 255).astype(np.uint8)
    img = np.full((H, W, 3), 60.0) + rng.normal(0, 2.0, (H, W, 3))
    # printed square: paper with a black square, by inverse mapping of the pixels near it
    cam = scene.camera()
    sqp = scene.project(sc, sc["square"])
    x0, y0 = np.floor(sqp.min(0) - 40).astype(int)
    x1, y1 = np.ceil(sqp.max(0) + 40).astype(int)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    centre = sc["square"].mean(0)
    a1 = _unit(sc["square"][3] - sc["square"][0])
    a2 = _unit(sc["square"][1] - sc["square"][0])

    def uv(px, py):
        xn = cam.undistort(np.c_[px, py], scene.size)
        ray = np.c_[xn, np.ones(len(xn))] @ sc["Rc"]
        lam = ((centre - sc["cpos"]) @ sc["n_scr"]) / (ray @ sc["n_scr"])
        P = sc["cpos"] + lam[:, None] * ray
        return (P - centre) @ a1, (P - centre) @ a2

    # pixel centres first; only pixels within ~2 px of an edge are supersampled (SQUARE_SS^2 samples)
    u, v = uv(xx.ravel(), yy.ravel())
    hs = 0.5 * scene.square_mm
    acc = ((np.abs(u) < hs) & (np.abs(v) < hs)).astype(float)
    U, V = u.reshape(xx.shape), v.reshape(xx.shape)
    mm_px = float(np.median(np.hypot(np.diff(U, axis=1)[:-1], np.diff(V, axis=1)[:-1])))  # screen mm per pixel
    near = ((np.abs(np.abs(u) - hs) < 2 * mm_px) & (np.abs(v) < hs + 2 * mm_px)) | (
        (np.abs(np.abs(v) - hs) < 2 * mm_px) & (np.abs(u) < hs + 2 * mm_px)
    )
    idx = np.flatnonzero(near)
    offs = (np.arange(SQUARE_SS) + 0.5) / SQUARE_SS - 0.5
    sub = np.zeros(len(idx))
    for dx in offs:
        for dy in offs:
            uu, vv = uv(xx.ravel()[idx] + dx, yy.ravel()[idx] + dy)
            sub += ((np.abs(uu) < hs) & (np.abs(vv) < hs)) / SQUARE_SS**2
    acc[idx] = sub
    acc = acc.reshape(xx.shape)
    paper = (np.abs(xx - xx.mean()) < (x1 - x0) / 2 - 2) & (np.abs(yy - yy.mean()) < (y1 - y0) / 2 - 2)
    img[y0:y1, x0:x1] = np.where(paper[..., None], 200.0 - 185.0 * acc[..., None], img[y0:y1, x0:x1])
    # string: a dark thread (distance to its projected polyline)
    tt = np.linspace(0, 1, 400) if mode != "nostring" else np.zeros(0)
    sp = scene.project(sc, sc["string"][0] + tt[:, None] * (sc["string"][1] - sc["string"][0])) if len(tt) else []
    for i in range(len(sp) - 1):
        p, q = sp[i], sp[i + 1]
        lo, hi = np.floor(np.minimum(p, q) - 8).astype(int), np.ceil(np.maximum(p, q) + 8).astype(int)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, [W, H])
        if (hi <= lo).any():
            continue
        yy, xx = np.mgrid[lo[1] : hi[1], lo[0] : hi[0]]
        d = q - p
        tpar = np.clip(((xx - p[0]) * d[0] + (yy - p[1]) * d[1]) / (d @ d), 0, 1)
        dist = np.hypot(xx - p[0] - tpar * d[0], yy - p[1] - tpar * d[1])
        prof = np.exp(-0.5 * (dist / string_sigma) ** 2)
        sub = img[lo[1] : hi[1], lo[0] : hi[0]]
        np.minimum(sub, 60.0 - 25.0 * prof[..., None] + (sub - 60.0) * 0 + rng.normal(0, 0.5, sub.shape), out=sub)
    _spots_into(img, scene, sc, spot_sigma, 0.5 if mode == "lit" else 1.0)
    return np.clip(img, 0, 255).astype(np.uint8)


def _spots_into(img, scene, sc, spot_sigma, gain):
    """Spots: green Gaussians; the zero order is a saturated glare."""
    H, W = img.shape[:2]
    for m, P in sc["spots"].items():
        u = scene.project(sc, P)[0]
        if not (20 < u[0] < W - 20 and 20 < u[1] < H - 20):
            continue
        sig = 12.0 if m == 0 else spot_sigma
        amp = 900.0 if m == 0 else scene.spot_gain * gain * 170.0 * (0.6 + 0.4 * np.cos(m / 9.0) ** 2)
        r = int(5 * sig)
        yy, xx = np.mgrid[int(u[1]) - r : int(u[1]) + r + 1, int(u[0]) - r : int(u[0]) + r + 1]
        g = amp * np.exp(-0.5 * ((xx - u[0]) ** 2 + (yy - u[1]) ** 2) / sig**2)
        img[yy, xx, 1] += g
        img[yy, xx, 0] += 0.15 * g
        img[yy, xx, 2] += 0.15 * g
    return img


def _bumped(img, bump):
    """The camera knocked between two sets: the image shifted by (dx, dy) px and turned by rot deg about its centre."""
    from scipy import ndimage as ndi

    dx, dy, rot = bump
    H, W = img.shape[:2]
    a = np.radians(rot)
    Rm = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])  # (row, col) frame
    c = np.array([H / 2, W / 2])
    off = c - Rm @ (c + np.array([dy, dx]))
    out = np.stack([ndi.affine_transform(img[..., k].astype(float), Rm, off, order=1) for k in range(3)], -1)
    return np.clip(out, 0, 255).astype(np.uint8)


def make_burst(out_dir, n_photos=5, scene: Scene | None = None, seed=0, n_dark=0, bump=None, n_nostring=0) -> dict:
    """Render a synthetic burst and write photos, marks.json, camera.json, faro.csv and truth.json to out_dir.
    n_dark > 0: a split burst instead, n_dark dark frames (DARK_*, spots only) and n_photos lit frames (LIT_*, string
    and square); `bump` = (dx px, dy px, turn deg) moves the camera between the two sets."""
    scene = scene or Scene()
    sc = scene.build()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths, dark = [], []
    for i in range(n_dark):
        p = out / f"DARK_{i + 1:04d}.png"
        Image.fromarray(render(scene, sc, rng, mode="dark")).save(p)
        dark.append(p)
    for i in range(n_photos):
        p = out / (f"LIT_{i + 1:04d}.png" if n_dark else f"SYN_{i + 1:04d}.png")
        img = render(scene, sc, rng, mode="lit" if n_dark else "both")
        Image.fromarray(_bumped(img, bump) if bump else img).save(p)
        paths.append(p)
    bare = []
    for i in range(n_nostring):
        p = out / f"NOSTR_{i + 1:04d}.png"
        Image.fromarray(render(scene, sc, rng, mode="nostring")).save(p)
        bare.append(p)
    pr = lambda P: (scene.project(sc, P)[0] + rng.normal(0, 2, 2)).round(1).tolist()  # noqa: E731 - "clicks"
    ms = sorted(sc["spots"])
    marks = dict(
        photo=paths[0].name,
        zero_order=pr(sc["spots"][0]),
        row_point=pr(sc["spots"][ms[-4]]),
        string=[pr(sc["string"][0] * 0.8 + sc["string"][1] * 0.2), pr(sc["string"][0] * 0.2 + sc["string"][1] * 0.8)],
        rectangles=[[pr(c) for c in sc["square"]]],
    )
    with open(out / "marks.json", "w") as fh:
        json.dump(marks, fh, indent=1)
    scene.camera().to_json(out / "camera.json")
    with open(out / "faro.csv", "w") as fh:
        fh.write("name,x,y,z\n")
        named = [("string_low", sc["string"][0]), ("string_high", sc["string"][1])]
        named += [(f"screen{i + 1}", p) for i, p in enumerate(sc["square"])]
        named += [(f"grid{i + 1}", p) for i, p in enumerate(sc["smr"])]
        named += [("beam_spot", scene.grid_centre)]  # where the beam passes through the grid
        for name, p in named:
            fh.write(f"{name},{p[0]:.4f},{p[1]:.4f},{p[2]:.4f}\n")
    ref = sc["smr"][1] - sc["smr"][0]
    ref = _unit(ref - (ref @ sc["n_grid"]) * sc["n_grid"])
    view = -sc["n_grid"]
    theta_smr = float(np.degrees(np.arctan2(np.cross(ref, sc["w"]) @ view, ref @ sc["w"])))
    truth = dict(
        wire_deg=scene.wire_deg,
        delta_deg=scene.delta_deg,
        psi_deg=scene.psi_deg,
        theta_smr_deg=theta_smr,
        photos=[p.name for p in paths],
        dark_photos=[p.name for p in dark],
        nostring_photos=[p.name for p in bare],
    )
    with open(out / "truth.json", "w") as fh:
        json.dump(truth, fh, indent=1)
    return truth
