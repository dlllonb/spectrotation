"""v0.2: the two-camera wall bundle recovers both cameras from one board layout; the marker-free checkerboard finder
locates the inner corners of a rendered, perspective-warped board."""
import numpy as np
import pytest

from spectrotation import boards as BD
from spectrotation import bundle as BU
from spectrotation import jointwall


def _two_cameras(noise=0.1, seed=2, size=(6000, 4000)):
    rng = np.random.default_rng(seed)
    grid = np.array([[i * 25.0, j * 25.0] for j in range(1, 7) for i in range(1, 9)])
    layout = [(-1200, -300, 0.05), (0, -350, -0.03), (1100, -250, 0.02), (-1100, 300, -0.04), (50, 350, 0.01),
              (1200, 320, 0.03)]
    cams = {"a": (8000.0, 0.03, 35.0, 5000.0), "b": (3000.0, 0.005, -10.0, 3000.0)}
    boards = {c: {} for c in cams}
    for c, (f, k1, yaw, dist) in cams.items():
        a = np.radians(yaw)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        t = np.array([0.0, 0.0, dist])
        for k, (u, v, th) in enumerate(layout):
            Rz = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            w = grid @ Rz.T + [u, v]
            P = np.c_[w, np.zeros(len(w))] @ R.T + t
            px = jointwall._project(P, f, k1, np.array(size) / 2) + rng.normal(0, noise, (len(w), 2))
            boards[c][chr(65 + k)] = (px, grid)
    return boards, cams, size


def test_bundle_recovers_both_cameras():
    boards, cams, size = _two_cameras()
    f0 = {c: v[0] * 0.97 for c, v in cams.items()}
    r = BU.fit(boards, f0, size)
    for c, (f, k1, _, _) in cams.items():
        assert abs(r["cams"][c]["f"] / f - 1) < 0.003
        assert abs(r["cams"][c]["k1"] - k1) < 0.003
    assert r["rms"] < 0.2
    loo = BU.leave_one_out(boards, f0, size)
    assert set(loo) == set(boards["a"])
    assert BU.jackknife([loo[b]["cams"]["a"]["f"] for b in loo]) < 0.01 * cams["a"][0]


def test_find_checker_on_a_rendered_board():
    import cv2

    sq, nx, ny = 40, 9, 7
    board = np.full(((ny + 2) * sq, (nx + 2) * sq), 230, np.uint8)  # white sheet, one-square margin
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                board[(j + 1) * sq:(j + 2) * sq, (i + 1) * sq:(i + 2) * sq] = 25
    h, w = board.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[300, 210], [760, 250], [740, 640], [290, 600]])
    H = cv2.getPerspectiveTransform(src, dst)
    img = np.full((900, 1100), 60, np.uint8)  # dark wall
    warped = cv2.warpPerspective(board, H, (1100, 900), borderValue=0)
    mask = cv2.warpPerspective(np.ones_like(board), H, (1100, 900)) > 0
    img[mask] = warped[mask]
    d = BD.find_checker(img.astype(float), (200, 900, 120, 750), (nx, ny))
    assert d is not None and len(d["px"]) == (nx - 1) * (ny - 1)
    # a square edge drawn at array index k lies at k - 0.5 in pixel-centre coordinates (cornerSubPix, warpPerspective)
    truth = cv2.perspectiveTransform(((d["obj"] + 1) * sq - 0.5)[None].astype(np.float32), H)[0]
    # the corner order may run either way: compare as sets
    dist = np.min(np.linalg.norm(d["px"][:, None] - truth[None], axis=2), axis=1)
    assert np.max(dist) < 0.15


def test_bundle_recovers_board_normals():
    """The wall normal in each camera's frame (the board plane's normal, pointing away from the camera) is recovered."""
    boards, cams, size = _two_cameras()
    f0 = {c: v[0] * 0.97 for c, v in cams.items()}
    r = BU.fit(boards, f0, size)
    for c, (_, _, yaw, _) in cams.items():
        a = np.radians(yaw)
        truth = np.array([np.sin(a), 0.0, np.cos(a)])  # R[:, 2] of the synthetic camera (R @ ez, t along +z)
        n = np.asarray(r["cams"][c]["normal"], float)
        ang = np.degrees(np.arccos(np.clip(n @ truth / np.linalg.norm(n), -1, 1)))
        assert ang < 0.05, (c, ang)
    assert max(r["per_board"].values()) < 0.2


def test_bundle_fails_loudly():
    boards, cams, size = _two_cameras(noise=0.1)
    f0 = {c: v[0] * 0.97 for c, v in cams.items()}
    with pytest.raises(ValueError, match="max_rms"):
        BU.fit(boards, f0, size, max_rms=0.01)  # 0.1 px noise: rms ~0.14 px
    three = {c: {b: v for b, v in d.items() if b in "ABC"} for c, d in boards.items()}
    with pytest.raises(ValueError, match=">= 4 boards"):
        BU.leave_one_out(three, f0, size)


def _render_checker(nx, ny, portrait, sq=40):
    import cv2

    cols, rows = (ny, nx) if portrait else (nx, ny)
    board = np.full(((rows + 2) * sq, (cols + 2) * sq), 230, np.uint8)
    for j in range(rows):
        for i in range(cols):
            if (i + j) % 2 == 0:
                board[(j + 1) * sq:(j + 2) * sq, (i + 1) * sq:(i + 2) * sq] = 25
    h, w = board.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[300, 150], [300 + 0.95 * w, 170], [290 + 0.93 * w, 150 + h], [290, 140 + h]])
    H = cv2.getPerspectiveTransform(src, dst)
    img = np.full((1000, 1100), 60, np.uint8)
    warped = cv2.warpPerspective(board, H, (1100, 1000), borderValue=0)
    mask = cv2.warpPerspective(np.ones_like(board), H, (1100, 1000)) > 0
    img[mask] = warped[mask]
    return img.astype(float)


def test_find_checker_portrait_board_labels():
    """A board standing portrait in the image (its long side vertical) is labelled inside the board's own corner
    range, 1..nx-1 along x and 1..ny-1 along y, like a landscape board (12-16 fix: was nx - i)."""
    nx, ny = 9, 7
    for portrait in (False, True):
        d = BD.find_checker(_render_checker(nx, ny, portrait), (200, 1000, 60, 960), (nx, ny))
        assert d is not None and len(d["px"]) == (nx - 1) * (ny - 1), portrait
        o = d["obj"]
        assert o[:, 0].min() == 1 and o[:, 0].max() == nx - 1, (portrait, o.min(0), o.max(0))
        assert o[:, 1].min() == 1 and o[:, 1].max() == ny - 1, (portrait, o.min(0), o.max(0))
        assert len({tuple(v) for v in o}) == len(o)
