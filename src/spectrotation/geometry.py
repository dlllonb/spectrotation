"""Camera, screen and the 3-D diffraction model.

Frames and conventions
- Camera frame: x right, y down, z along the optical axis (mm). Pixels follow the pinhole model with focal length f
  (px), principal point at the image centre and optional radial distortion k1.
- Screen: the flat surface the spectrum lands on, a plane n.P = d (n = unit normal pointing away from the camera).
  In-plane axes: h (horizontal, to the right in the image) and v = n x h (in-plane "vertical", downward).
- Grid model (7 parameters p = du, dv, L, theta, psi, s, tv), fitted to the order positions of one photo:
    du, dv  0th-order position on the screen relative to the anchor pixel's position (mm, along h and v)
    L       grid to 0th-order distance along the beam (mm)
    theta   beam yaw vs the screen normal (rad)
    psi     direction of the grating vector (perpendicular to the wires) in the grid plane, from the grid's
            horizontal axis e1 (rad)
    s       lambda / d (wavelength over wire pitch)
    tv      vertical tilt of the grid normal relative to the beam (rad)
  Fixed in a fit (varied for the geometry systematics): fan pitch phi (beam elevation; 0 = grid at screen height),
  horizontal grid tilt, focal length, lens k1, screen plane.
- Orders: a grid lit along its normal diffracts order m along t + sqrt(1 - |t|^2) ng, t = b_perp + m s g, where g is
  the grating vector in the grid plane.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.optimize import least_squares

X_SCALE = [10, 10, 500, 0.1, 0.01, 0.003, 0.01]  # typical parameter scales for the optimiser
PARAMS = ("du", "dv", "L", "theta", "psi", "s", "tv")


def unit(v) -> np.ndarray:
    """Unit vector."""
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


@dataclass
class Calibration:
    """Camera and screen geometry, from the ChArUco boards (Stage 3) or given by hand.

    board_point / board_normal: a point on, and the normal of, the plane the boards lie on (camera frame, mm).
    screen_offset_mm: how far the screen surface is in front of that plane (toward the camera), e.g. a bar mounted
    on the doors. alt_normals: other estimates of the normal (e.g. one per board) used for the systematics.
    start: model parameters from the reference photo, used as the fit start for every photo.
    """

    f_px: float
    size: tuple[int, int]
    board_point: list
    board_normal: list
    screen_offset_mm: float = 0.0
    k1: float = 0.0
    alt_normals: dict = field(default_factory=dict)
    start: list | None = None
    reference_photo: str | None = None
    # v0.1.5: the wall model measured by ONE joint fit of all boards (jointwall.py: f, k1 and the plane fitted
    # together, each board free in the plane). wall_err_deg = its uncertainty on the angle (leave-one-board-out
    # jackknife); when set, the focal-length, lens and single-board plane variations are not added (they are what
    # the joint fit measures). None: the v0.1.x per-board wall model and its variations.
    wall_err_deg: float | None = None
    # v0.1.5: +- range of the horizontal grid tilt (fixed at 0 in the fit) for the systematics; None = the v0.1.x
    # single +2 deg variation
    grid_tilt_err_deg: float | None = None

    def to_json(self, path) -> None:
        """Write the calibration to a JSON file."""
        with open(path, "w") as fh:
            json.dump(asdict(self), fh, indent=1)

    @classmethod
    def from_json(cls, path) -> "Calibration":
        """Read a calibration written by to_json."""
        with open(path) as fh:
            d = json.load(fh)
        d["size"] = tuple(d["size"])
        return cls(**d)


class Model:
    """The diffraction model for one choice of the fixed geometry (a calibration plus optional variations)."""

    def __init__(
        self,
        cal: Calibration,
        *,
        f_px=None,
        normal=None,
        screen_offset_mm=None,
        fan_pitch_deg=0.0,
        k1=None,
        grid_tilt_deg=(0.0, 0.0),
    ):
        self.cal = cal
        self.f = cal.f_px if f_px is None else f_px
        self.k1 = cal.k1 if k1 is None else k1
        self.cx, self.cy = cal.size[0] / 2, cal.size[1] / 2
        self.n = unit(cal.board_normal if normal is None else normal)
        off = cal.screen_offset_mm if screen_offset_mm is None else screen_offset_mm
        self.d = float(np.asarray(cal.board_point) @ self.n - off)
        h = unit(np.cross([0.0, 1.0, 0.0], self.n))
        self.h = h if h[0] > 0 else -h
        self.v = np.cross(self.n, self.h)
        self.phi = np.radians(fan_pitch_deg)
        self.tilt = np.radians(grid_tilt_deg)

    # ---------------------------------------------------------------- camera <-> screen
    def rays(self, px) -> np.ndarray:
        """Unit viewing rays (camera frame) for full-frame pixel positions."""
        px = np.atleast_2d(np.asarray(px, float))
        x = (px[:, 0] - self.cx) / self.f
        y = (px[:, 1] - self.cy) / self.f
        r2 = x * x + y * y
        return np.c_[x / (1 + self.k1 * r2), y / (1 + self.k1 * r2), np.ones(len(x))]

    def pixel_to_screen(self, px) -> np.ndarray:
        """Pixels -> 3-D points on the screen plane (mm, camera frame), shape (N, 3)."""
        r = self.rays(px)
        return r * (self.d / (r @ self.n))[:, None]

    def screen_uv(self, px):
        """Pixels -> position on the screen: (u along h, v along v), mm."""
        P = self.pixel_to_screen(px)
        return P @ self.h, P @ self.v

    def uv_to_point(self, u, v, depth_mm=0.0) -> np.ndarray:
        """Screen coordinates (and an optional distance in front of the screen) -> 3-D points."""
        u, v = np.atleast_1d(u), np.atleast_1d(v)
        return (self.d - depth_mm) * self.n + u[:, None] * self.h + v[:, None] * self.v

    def project(self, P) -> np.ndarray:
        """3-D points (N, 3) -> pixels (N, 2)."""
        P = np.atleast_2d(P)
        x, y = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
        r2 = x * x + y * y
        return np.c_[self.f * x * (1 + self.k1 * r2) + self.cx, self.f * y * (1 + self.k1 * r2) + self.cy]

    # ---------------------------------------------------------------- the grid
    def frame(self, p, anchor):
        """Grid position G, beam b, grid normal ng, grid axes e1 (horizontal) / e2, 0th position P0."""
        du, dv, L, theta, psi, s, tv = p
        P0 = self.pixel_to_screen(anchor)[0] + du * self.h + dv * self.v
        b = unit(np.cos(self.phi) * (np.cos(theta) * self.n + np.sin(theta) * self.h) + np.sin(self.phi) * self.v)
        G = P0 - L * b
        ng = unit(b + self.tilt[0] * self.h + (self.tilt[1] + tv) * self.v)
        e1 = unit(np.cross(self.v, ng))
        e1 = e1 if e1 @ self.h > 0 else -e1
        e2 = np.cross(ng, e1)
        return G, b, ng, e1, e2, P0

    def predict(self, p, m, anchor, dpsi=0.0) -> np.ndarray:
        """Pixel positions of orders m (may be non-integer, for drawing the model as a curve)."""
        m = np.atleast_1d(np.asarray(m, float))
        G, b, ng, e1, e2, _ = self.frame(p, anchor)
        g = np.cos(p[4] + dpsi) * e1 + np.sin(p[4] + dpsi) * e2
        t = (b - (b @ ng) * ng)[None, :] + m[:, None] * p[5] * g[None, :]
        k = t + np.sqrt(np.clip(1 - (t**2).sum(1), 1e-9, 1))[:, None] * ng[None, :]
        tau = (self.d - self.n @ G) / (k @ self.n)
        return self.project(G[None, :] + tau[:, None] * k)

    def fit(self, orders, pix, sigma, anchor, start, max_nfev=3000) -> "Fit":
        """Least-squares fit of the 7 parameters to one photo's order positions."""
        orders, pix, sigma = np.asarray(orders), np.asarray(pix, float), np.asarray(sigma, float)

        def res(p):
            return ((self.predict(p, orders, anchor) - pix) / sigma[:, None]).ravel()

        sol = least_squares(res, np.asarray(start, float), x_scale=X_SCALE, max_nfev=max_nfev)
        dof = max(len(sol.fun) - len(sol.x), 1)
        try:
            cov = np.linalg.inv(sol.jac.T @ sol.jac) * np.sum(sol.fun**2) / dof
        except np.linalg.LinAlgError:
            cov = np.full((7, 7), np.nan)
        resid = self.predict(sol.x, orders, anchor) - pix
        return Fit(params=sol.x, cov=cov, resid_px=resid, anchor=np.asarray(anchor, float), success=bool(sol.success))

    # ---------------------------------------------------------------- angles and description
    def angle_vs_direction(self, p, anchor, direction) -> float:
        """psi minus the angle of a 3-D direction projected into the grid plane (deg).

        0 = grating vector parallel to the direction (wires perpendicular to it); + = grid clockwise relative to it,
        seen from the laser side.
        """
        _, _, ng, e1, e2, _ = self.frame(p, anchor)
        s = np.asarray(direction, float)
        s = s - (s @ ng) * ng
        return float(np.degrees(p[4] - np.arctan2(s @ e2, s @ e1)))

    def image_rotation(self, p, anchor, orders, delta_deg, outer_px) -> float:
        """Rotation of the order row in the image (deg) for a grid rotation delta (the multiple-image estimator)."""
        a = self.predict(p, orders, anchor)
        b = self.predict(p, orders, anchor, dpsi=np.radians(delta_deg))
        x0 = self.predict(p, [0], anchor)[0, 0]
        sel = np.abs(a[:, 0] - x0) >= outer_px
        return float(np.degrees(np.arctan(np.polyfit(a[sel, 0] - x0, b[sel, 1] - a[sel, 1], 1)[0])))

    def describe(self, p, anchor) -> dict:
        """The fitted geometry in physical units: distances (m), yaws and grid tilt (deg), lambda/d, psi."""
        G, b, ng, e1, e2, P0 = self.frame(p, anchor)
        return dict(
            grid_to_screen_m=float((self.d - self.n @ G) / 1000),
            grid_to_0th_m=float(p[2] / 1000),
            beam_yaw_deg=float(np.degrees(p[3])),
            camera_yaw_deg=float(np.degrees(np.arctan2(self.n[0], self.n[2]))),
            camera_to_screen_m=float(self.d / 1000),
            camera_to_grid_m=float(np.linalg.norm(G) / 1000),
            lambda_over_d=float(p[5]),
            psi_deg=float(np.degrees(p[4])),
            grid_vertical_tilt_deg=float(np.degrees(p[6])),
        )


@dataclass
class Fit:
    """A model fit to one photo: params (du, dv, L, theta, psi, s, tv), covariance, pixel residuals, anchor
    (the 0th-order pixel position) and whether the optimiser converged."""

    params: np.ndarray
    cov: np.ndarray
    resid_px: np.ndarray
    anchor: np.ndarray
    success: bool

    @property
    def psi_err_deg(self) -> float:
        """Statistical error of psi from the fit covariance (deg)."""
        return float(np.degrees(np.sqrt(self.cov[4, 4])))


def variants(cal: Calibration) -> dict:
    """Geometry variations for the systematics: name -> Model keyword arguments. Pairs are listed together."""
    joint = getattr(cal, "wall_err_deg", None) is not None
    gt = getattr(cal, "grid_tilt_err_deg", None)
    v = {
        "Screen depth": [
            dict(screen_offset_mm=cal.screen_offset_mm - 60.0),
            dict(screen_offset_mm=cal.screen_offset_mm + 90.0),
        ],
        "Beam pitch": [dict(fan_pitch_deg=-5.0), dict(fan_pitch_deg=5.0)],
        "Grid tilt (horizontal)": [dict(grid_tilt_deg=(2.0, 0.0))] if gt is None
        else [dict(grid_tilt_deg=(gt, 0.0)), dict(grid_tilt_deg=(-gt, 0.0))],
    }
    if not joint:  # with a joint wall fit these are measured (Calibration.wall_err_deg)
        v["Focal length"] = [dict(f_px=cal.f_px * 0.98), dict(f_px=cal.f_px * 1.02)]
        v["Lens distortion"] = [dict(k1=cal.k1 - 0.02), dict(k1=cal.k1 + 0.02)]
        if cal.alt_normals:
            v["Screen-plane orientation"] = [dict(normal=n) for n in cal.alt_normals.values()]
    return v
