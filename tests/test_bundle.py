"""v0.2: the two-camera wall bundle recovers both cameras from one board layout; the marker-free checkerboard finder
locates the inner corners of a rendered, perspective-warped board."""
import numpy as np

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
