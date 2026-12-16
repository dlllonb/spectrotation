"""Calibration: camera and screen geometry from ChArUco boards, and the model fit to a reference photo.

1. Boards: every ArUco marker in the photo is found, markers are grouped into boards by proximity (several identical
   boards share the same marker ids, so position is what tells them apart), and each group's chessboard corners are
   interpolated with OpenCV's CharucoDetector.
2. Poses: solvePnP with a nominal pinhole camera (focal length given; principal point at the image centre; no
   distortion) gives each board's plane in the camera frame. Poses from several photos are averaged (the camera
   barely moves between photos of one session).
3. Screen plane: normal = mean of the board normals, through the mean of the board centres, moved screen_offset_mm
   toward the camera (e.g. a bar mounted in front of the doors). Each board's own normal is kept for the systematics.
4. Reference photo: the diffraction model is fitted from a grid of starting points; the solution is the start for
   every later photo.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from . import spots as sp
from .geometry import Calibration, Model
from .io import load


@dataclass
class BoardSpec:
    """A ChArUco board design (calib.io style). legacy=None tries both OpenCV corner conventions, keeps the better."""

    cols: int = 11
    rows: int = 8
    square_mm: float = 20.0
    marker_mm: float = 15.0
    dictionary: str = "DICT_5X5_1000"
    legacy: bool | None = None

    def board(self, legacy: bool):
        dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        b = cv2.aruco.CharucoBoard((self.cols, self.rows), self.square_mm, self.marker_mm, dic)
        b.setLegacyPattern(legacy)
        return b

    @property
    def n_markers(self) -> int:
        return self.cols * self.rows // 2


def _params():
    prm = cv2.aruco.DetectorParameters()
    prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    prm.minMarkerPerimeterRate = 0.002  # relative to the image size: 0.01 dropped the ~10 px markers of a 16 mm lens
    prm.adaptiveThreshWinSizeMin, prm.adaptiveThreshWinSizeMax, prm.adaptiveThreshWinSizeStep = 5, 45, 4
    prm.perspectiveRemovePixelPerCell = 8
    prm.perspectiveRemoveIgnoredMarginPerCell = 0.2
    return prm


CLAHE = ((3.0, 16), (2.0, 64))  # (clip limit, tiles): local contrast for boards in lit and in dark / dim photos


def _gray(photo) -> np.ndarray:
    """Plain grey image (uint8); local contrast is applied per detection attempt (see _find_any)."""
    return cv2.cvtColor(np.clip(photo.rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)


def find_boards(gray, spec: BoardSpec, legacy: bool, min_markers: int = 4):
    """All boards in a grey image: list of (corners (N, 2) px, corner ids (N,)), sorted left to right."""
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.dictionary))
    mc, mi, _ = cv2.aruco.ArucoDetector(dic, _params()).detectMarkers(gray)
    if mi is None:
        return []
    mi = mi.ravel()
    keep = mi < spec.n_markers
    mc = [c.reshape(4, 2) for c, k in zip(mc, keep) if k]
    if len(mc) < min_markers:
        return []
    centres = np.array([c.mean(0) for c in mc])
    side = float(np.median([np.linalg.norm(c[1] - c[0]) for c in mc]))
    square_px = side * spec.square_mm / spec.marker_mm
    # markers of one board can be separated by undetected ones; separate boards are normally >= a board width apart
    groups = fcluster(linkage(centres, "single"), t=0.5 * min(spec.cols, spec.rows) * square_px, criterion="distance")
    board = spec.board(legacy)
    out = []
    for g in np.unique(groups):
        sel = groups == g
        if sel.sum() < min_markers:
            continue
        pad = 2.5 * square_px
        x0, y0 = np.maximum(centres[sel].min(0) - pad, 0).astype(int)
        x1, y1 = (centres[sel].max(0) + pad).astype(int)
        cd = cv2.aruco.CharucoDetector(board, cv2.aruco.CharucoParameters(), _params())
        cc, ci, _, _ = cd.detectBoard(gray[y0:y1, x0:x1])
        if ci is not None and len(ci) >= 6:
            out.append((cc.reshape(-1, 2) + [x0, y0], ci.ravel()))
    return sorted(out, key=lambda t: t[0][:, 0].mean())


def _find_any(gray, spec: BoardSpec, legacy: bool):
    """find_boards with two local-contrast settings, each at the photo's scale and on a 2x upsampled copy (small
    boards, wide lenses, resized or dark photos): whichever attempt gives the most corners."""
    best, nb = [], -1
    for clip, tiles in CLAHE:
        g = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(gray)
        for f in (1, 2):
            gg = g if f == 1 else cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
            # pixel centres: x_native = (x_up + 0.5) / f - 0.5 (v0.1.5; v0.1.x divided by f: +0.25 px at f = 2)
            found = [((c + 0.5) / f - 0.5, i) for c, i in find_boards(gg, spec, legacy)]
            n = sum(len(i) for _, i in found)
            if n > nb:
                best, nb = found, n
    return best


def board_pose(spec: BoardSpec, legacy: bool, corners, ids, f_px: float, size) -> dict:
    """Pose of one board from its detected corners (solvePnP): normal, centre, corner points, reprojection rms."""
    obj = spec.board(legacy).getChessboardCorners()[ids]
    K = np.array([[f_px, 0, size[0] / 2], [0, f_px, size[1] / 2], [0, 0, 1]])
    ok, rv, tv = cv2.solvePnP(obj, corners, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    proj, _ = cv2.projectPoints(obj, rv, tv, K, None)
    R, _ = cv2.Rodrigues(rv)
    n = R[:, 2] * np.sign(R[2, 2])  # normal pointing away from the camera
    return dict(
        n_corners=len(ids),
        normal=n,
        centre_mm=R @ obj.mean(0) + tv.ravel(),
        points_mm=obj @ R.T + tv.ravel(),
        reproj_px=float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - corners) ** 2, 1)))),
        corners=corners,
    )


def _match(prev_centres, centre_px, tol):
    for k, c in enumerate(prev_centres):
        if np.linalg.norm(c - centre_px) < tol:
            return k
    return None


def board_poses(photos, spec: BoardSpec, f_px: float, size, min_corners: int = 20) -> tuple[dict, bool]:
    """Board poses averaged over photos. Boards are matched between photos by image position. Returns
    ({label: dict(normal, centre_mm, n_photos, n_corners, reproj_px, centre_px, used)}, legacy). Boards with fewer
    than min_corners corners (median over photos) are reported with used=False and left out of the screen plane."""
    grays, scales = [], []
    for p in photos:
        ph = load(p, full_size=size)
        grays.append(_gray(ph))
        scales.append(np.asarray(ph.scale, float))  # corners are found in the photo's own pixels
        del ph
    legacy = spec.legacy
    if legacy is None:  # the corner convention that finds more corners
        counts = {lg: sum(len(i) for g in grays[:3] for _, i in _find_any(g, spec, lg)) for lg in (False, True)}
        legacy = counts[True] > counts[False]
    seen, poses = [], []
    for g, sc in zip(grays, scales):
        for corners, ids in _find_any(g, spec, legacy):
            corners = corners * sc
            c_px = corners.mean(0)
            k = _match(seen, c_px, tol=0.5 * float(np.min(np.ptp(corners, axis=0))) + 50.0)
            if k is None:
                seen.append(c_px)
                poses.append([])
                k = len(seen) - 1
            poses[k].append(board_pose(spec, legacy, corners, ids, f_px, size))
    out = {}
    for k in np.argsort([c[0] for c in seen]):
        ps = poses[k]
        nrm = np.mean([p["normal"] for p in ps], 0)
        out[chr(ord("A") + len(out))] = dict(
            normal=nrm / np.linalg.norm(nrm),
            centre_mm=np.mean([p["centre_mm"] for p in ps], 0),
            n_photos=len(ps),
            points_mm=np.vstack([p["points_mm"] for p in ps]),
            n_corners=int(np.median([p["n_corners"] for p in ps])),
            reproj_px=float(np.median([p["reproj_px"] for p in ps])),
            centre_px=seen[k],
            corners=max(ps, key=lambda p: p["n_corners"])["corners"],
            used=bool(np.median([p["n_corners"] for p in ps]) >= min_corners),
        )
    return out, legacy


def fit_reference(spots: sp.Spots, model: Model, options=None):
    """Fit the 7-parameter model to the reference photo from a grid of starting points; returns the best Fit."""
    from .single import Options

    o = options or Options()
    orders, pix, sig, anchor = sp.observations(
        spots, positions=o.positions, weights=o.weights, sigma=o.sigma, max_clip=o.max_clip
    )
    best = None
    for L in (1500.0, 2500.0, 4000.0):
        for th in np.radians([-20.0, 0.0, 20.0]):
            for s0 in (0.015, 0.025, 0.035):
                f = model.fit(orders, pix, sig, anchor, [0, 0, L, th, 0.0, s0, 0.0], max_nfev=2000)
                cost = float(np.sum((f.resid_px / sig[:, None]) ** 2))
                if best is None or cost < best[0]:
                    best = (cost, f)
    return best[1]


def calibrate(
    board_photos,
    reference_photo,
    *,
    f_px: float,
    size=None,
    spec: BoardSpec = BoardSpec(),
    screen_boards=None,
    screen_offset_mm: float = 0.0,
    channel: str = "green",
    min_corners: int = 20,
    screen_normal: str = "boards",
    line_photo=None,
    line_region=None,
    single_board_sd_deg: float = 3.0,
    min_board_sd_deg: float = 1.0,
    min_line_sd_deg: float = 0.25,
) -> tuple[Calibration, dict]:
    """Calibration from board photos and a reference photo of the spectrum.

    f_px: focal length in pixels (lens focal length / pixel pitch, corrected for focus distance).
    screen_boards: labels of the boards on the screen's plane (default: all found).
    min_corners: boards with fewer ChArUco corners (median over photos) are not used for the plane.
    screen_normal: "boards" (v0.1.3: mean of the boards' normals; the boards' own normals are the orientation
    systematic) or "combined": the boards and the wall's straight lines (wall.wall_normal on line_photo, e.g. a mean
    photo; line_region optional) combined by inverse variance in the two angles. Each board counts as one estimate
    with sd = the boards' spread (at least min_board_sd_deg; single_board_sd_deg for a single board); the lines with
    their sd (bootstrap and selection spread; at least min_line_sd_deg: on 12-11 cam2 the full frame and a
    hand-picked wall region differ by 0.24 deg). The orientation systematic is then +-1 sd of the combination about
    each axis.
    Returns the Calibration and a report dict (board poses, reference fit) for the calibration plot.
    """
    if size is None:
        ph = load(reference_photo)
        size = (ph.rgb.shape[1], ph.rgb.shape[0])
    boards, legacy = board_poses(board_photos, spec, f_px, size, min_corners=min_corners)
    use = [b for b, p in boards.items() if p["used"]] if screen_boards is None else list(screen_boards)
    if not use:
        raise RuntimeError("no ChArUco boards with enough corners found")
    nrm = np.mean([boards[b]["normal"] for b in use], 0)
    nrm /= np.linalg.norm(nrm)
    point = np.mean([boards[b]["centre_mm"] for b in use], 0)
    alt = {f"board {b}": boards[b]["normal"].tolist() for b in use} if len(use) > 1 else {}
    lines = None
    if screen_normal not in ("boards", "combined"):
        raise ValueError(f"screen_normal must be 'boards' or 'combined', not {screen_normal!r}")
    if screen_normal == "combined":
        from . import wall

        if line_photo is None:
            raise ValueError("screen_normal='combined' needs line_photo")
        lp = load(line_photo, full_size=size)
        g = cv2.cvtColor(np.clip(lp.rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        del lp
        lines = wall.wall_normal(g, f_px, size, region=line_region)
        ang = np.array([wall.normal_angles(boards[b]["normal"]) for b in use])
        sd_b = np.maximum(ang.std(0, ddof=1), min_board_sd_deg) if len(use) > 1 else np.full(2, single_board_sd_deg)
        sd_l = tuple(max(x, min_line_sd_deg) for x in lines["sd_deg"])
        est = [(boards[b]["normal"], tuple(sd_b)) for b in use] + [(lines["normal"], sd_l)]
        nrm, sd = wall.combine(est)
        y, pch = wall.normal_angles(nrm)
        alt = {
            f"{s_:+d} sd about vertical": wall.normal_from_angles(y + s_ * sd[0], pch).tolist() for s_ in (-1, 1)
        } | {f"{s_:+d} sd about horizontal": wall.normal_from_angles(y, pch + s_ * sd[1]).tolist() for s_ in (-1, 1)}
        lines["combined_sd_deg"] = sd
        lines["boards_sd_deg"] = tuple(float(x) for x in sd_b)
    cal = Calibration(
        f_px=float(f_px),
        size=tuple(size),
        board_point=point.tolist(),
        board_normal=nrm.tolist(),
        screen_offset_mm=float(screen_offset_mm),
        alt_normals=alt,
        reference_photo=Path(reference_photo).name,  # the name only: no local paths in saved files
    )
    ref = load(reference_photo, full_size=size)
    spots = sp.detect(ref, channel)
    fit = fit_reference(spots, Model(cal))
    cal.start = [float(v) for v in fit.params]
    return cal, dict(boards=boards, legacy=legacy, screen_boards=use, reference_fit=fit, reference_spots=spots,
                     lines=lines)


def from_plane(
    reference_photo,
    *,
    f_px: float,
    plane_point_mm,
    plane_normal,
    size=None,
    screen_offset_mm: float = 0.0,
    alt_normals: dict | None = None,
    channel: str = "green",
) -> tuple[Calibration, dict]:
    """Calibration without ChArUco boards, from a screen plane known some other way (e.g. FARO points tied to the
    camera, or a bundle adjustment of other targets). plane_point_mm / plane_normal: a point on the screen plane and
    its normal, in the camera frame (x right, y down, z forward; mm). The normal may point either way. alt_normals:
    other estimates of the normal, used for the screen-orientation systematic. The diffraction model is fitted to the
    reference photo exactly as in `calibrate`."""
    if size is None:
        ph = load(reference_photo)
        size = (ph.rgb.shape[1], ph.rgb.shape[0])
    n = np.asarray(plane_normal, float)
    n = n / np.linalg.norm(n) * (1 if n[2] > 0 else -1)  # as from the boards: pointing away from the camera
    cal = Calibration(
        f_px=float(f_px),
        size=tuple(size),
        board_point=[float(v) for v in plane_point_mm],
        board_normal=n.tolist(),
        screen_offset_mm=float(screen_offset_mm),
        alt_normals={k: [float(x) for x in v] for k, v in (alt_normals or {}).items()},
        reference_photo=Path(reference_photo).name,
    )
    ref = load(reference_photo, full_size=size)
    spots = sp.detect(ref, channel)
    fit = fit_reference(spots, Model(cal))
    cal.start = [float(v) for v in fit.params]
    return cal, dict(boards={}, reference_fit=fit, reference_spots=spots)
