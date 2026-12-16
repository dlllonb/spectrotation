"""Checkerboard corners without markers (v0.2, from challenge_1214 s77).

ChArUco markers need ~5 px per bit cell to decode; on a wide wall seen from afar they are 1-2 px, while the checker
corners are still sharp. find_checker() needs only a box around one board and the board's square count:
paper (largest bright region) -> dark squares (blurred, thresholded, eroded apart) -> their diagonal lattice
(nearest neighbours, RANSAC homography) -> extent check -> predicted inner corners -> sub-pixel corners (window inside
the white margin of the squares). A few blur / erosion settings are tried; the solution with the smallest residual
about one homography is kept (flat boards: 0.1-0.2 px; a warped sheet shows as 0.5-1 px).
"""
from __future__ import annotations

import numpy as np


def _detect(g, nx, ny, blur_f, ero_f, paper_frac):
    import cv2
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree

    g = g.astype(np.float32)
    lab, n = ndi.label(g > np.percentile(g, 99.5) * 0.55)
    if n == 0:
        return None
    sizes = ndi.sum(np.ones_like(g), lab, range(1, n + 1))
    paper = ndi.binary_erosion(ndi.binary_fill_holes(lab == 1 + int(np.argmax(sizes))), iterations=3)
    sq = np.sqrt(paper_frac * paper.sum() / (nx * ny))  # square size guess from the paper area
    gb = cv2.GaussianBlur(g, (0, 0), max(0.7, blur_f * sq))
    vals = gb[paper]
    dark = paper & (gb < 0.5 * (np.percentile(vals, 10) + np.percentile(vals, 90)))
    er = ndi.binary_erosion(dark, iterations=max(1, int(round(ero_f * sq))))  # separate diagonal neighbours
    lab, n = ndi.label(er)
    if n < 10:
        return None
    area = ndi.sum(np.ones_like(g), lab, range(1, n + 1))
    med = np.median(area[area > 0.2 * area.max()])
    keep = [i + 1 for i in range(n) if 0.3 * med < area[i] < 2.5 * med]
    cen = np.array(ndi.center_of_mass(er, lab, keep))[:, ::-1]
    if len(cen) < 12:
        return None
    dd, ii = cKDTree(cen).query(cen, k=5)
    vecs = np.vstack([cen[ii[k, 1:]] - cen[k] for k in range(len(cen))])
    lens = np.linalg.norm(vecs, axis=1)
    nn = np.median(dd[:, 1])
    vecs = vecs[(lens > 0.7 * nn) & (lens < 1.3 * nn)]
    vecs[vecs[:, 0] < 0] *= -1
    ang = np.arctan2(vecs[:, 1], vecs[:, 0])
    d1, d2 = np.median(vecs[ang < 0], 0), np.median(vecs[ang >= 0], 0)
    o = cen[np.argmin(np.linalg.norm(cen - cen.mean(0), axis=1))]
    ab = np.rint(np.linalg.solve(np.c_[d1, d2], (cen - o).T).T)
    for _ in range(4):
        H, inl = cv2.findHomography(ab.astype(np.float32), cen.astype(np.float32), cv2.RANSAC, 0.25 * nn)
        ab = np.rint(cv2.perspectiveTransform(cen[None].astype(np.float64), np.linalg.inv(H))[0])
    ij = np.c_[ab[:, 0] + ab[:, 1], ab[:, 1] - ab[:, 0]]
    good = inl.ravel() > 0
    ij, cg = ij[good], cen[good]
    ij -= ij.min(0)
    span = ij.max(0) + 1
    if sorted(span.tolist()) != sorted([nx, ny]):
        return None
    gs = cv2.GaussianBlur(g, (0, 0), 0.7)
    Hs, _ = cv2.findHomography((ij + 0.5).astype(np.float32), cg.astype(np.float32))
    sx, sy = int(span[0]), int(span[1])
    obj = np.array([[i, j] for j in range(1, sy) for i in range(1, sx)], np.float32)
    pts = cv2.perspectiveTransform(obj[None], Hs)[0]
    sqi = float(np.sqrt(abs(np.linalg.det(Hs[:2, :2] / Hs[2, 2]))))
    win = max(2, int(0.11 * sqi))
    for _ in range(3):
        ref = cv2.cornerSubPix(gs, pts.copy().reshape(-1, 1, 2), (win, win), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)).reshape(-1, 2)
        H2, _ = cv2.findHomography(obj, ref)
        pts = cv2.perspectiveTransform(obj[None], H2)[0]
    rms = float(np.sqrt(np.mean(np.sum((ref - pts) ** 2, 1))))
    # long side along the board's x; portrait in the image (sx == ny): (i, j) -> (j, ny - i), a 90 deg turn that keeps
    # the corners inside 1..nx-1 x 1..ny-1 (before 12-16: nx - i, two squares off for a 9 x 7 board)
    o2 = obj if sx == nx else np.c_[obj[:, 1], ny - obj[:, 0]]
    return ref, o2, rms, sqi


def find_checker(gray, box, squares=(9, 7), paper_frac=0.6):
    """Inner corners of one checkerboard inside box = (x0, x1, y0, y1) of a gray full-frame image.

    Returns None or dict(px (N, 2) full-frame pixels, obj (N, 2) in squares, rms_px about one homography,
    square_px). paper_frac: fraction of the sheet covered by the pattern (for the first square-size guess)."""
    x0, x1, y0, y1 = (int(v) for v in box)
    crop = np.asarray(gray)[y0:y1, x0:x1]
    nx, ny = squares
    best = None
    for blur_f in (0.05, 0.12, 0.2):
        for ero_f in (0.1, 0.15, 0.22, 0.3):
            try:
                d = _detect(crop, nx, ny, blur_f, ero_f, paper_frac)
            except (ValueError, IndexError, np.linalg.LinAlgError, TypeError):
                d = None
            if d is not None and (best is None or d[2] < best[2]):
                best = d
    if best is None:
        return None
    px, obj, rms, sq = best
    return dict(px=px + [x0, y0], obj=np.asarray(obj, float), rms_px=rms, square_px=sq)


def orient_right(px, obj, squares=(9, 7)):
    """Corner order turned by 180 deg if needed so the board's +x points to the image's right (boards hanging level,
    cameras facing the wall): the same physical labelling in every camera."""
    import cv2

    H, _ = cv2.findHomography(np.asarray(obj, np.float32), np.asarray(px, np.float32))
    a = cv2.perspectiveTransform(np.array([[[4.0, 3.0], [5.0, 3.0]]], np.float32), H)[0]
    if a[1, 0] < a[0, 0]:
        return px, np.c_[squares[0] - obj[:, 0], squares[1] - obj[:, 1]]
    return px, obj
