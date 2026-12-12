"""Wall orientation from straight lines on a synthetic photo of a block wall (no photos needed)."""

import cv2
import numpy as np
import pytest

from spectrotation import wall


def _render(yaw, pitch, f=2800.0, size=(6240, 4160), scale=4, dist=4000.0):
    """A wall of 400 x 200 mm blocks (running bond), normal at (yaw, pitch), seen by a camera at the origin."""
    n = wall.normal_from_angles(yaw, pitch)
    up = np.array([0.0, -1.0, 0.0])
    h = np.cross(up, n)
    h /= np.linalg.norm(h)  # wall horizontal
    v = np.cross(n, h)  # wall vertical (up, in the plane)
    o = n * dist
    W, H = size[0] // scale, size[1] // scale
    img = np.full((H, W), 200, np.uint8)

    def proj(X):
        return (f * X[:2] / X[2] + np.array(size) / 2) / scale

    def seg(a, b):
        # sub-pixel end points (shift=4): rounding to whole pixels would flatten the small tilts of short joints
        cv2.line(img, tuple(np.round(16 * proj(a)).astype(int)), tuple(np.round(16 * proj(b)).astype(int)), 60, 2,
                 cv2.LINE_AA, 4)

    for i in range(-12, 13):  # courses
        seg(o + i * 200 * v - 4000 * h, o + i * 200 * v + 4000 * h)
        for j in range(-12, 13):  # head joints, staggered
            x = j * 400 + (200 if i % 2 else 0)
            seg(o + i * 200 * v + x * h, o + (i + 1) * 200 * v + x * h)
    return img


@pytest.mark.parametrize("yaw,pitch", [(-12.0, 2.0), (6.0, 1.0)])
def test_wall_normal_synthetic(yaw, pitch):
    r = wall.wall_normal(_render(yaw, pitch), 2800.0, (6240, 4160), n_boot=10)
    assert r["about_vertical_deg"] == pytest.approx(yaw, abs=0.2)
    # the rotation about the horizontal axis needs the far vertical vanishing point: weaker, but within its sd
    assert abs(r["about_horizontal_deg"] - pitch) < 3 * r["sd_deg"][1] + 0.1, r["sd_deg"]
    assert r["orthogonality_deg"] == pytest.approx(90.0, abs=0.3)


def test_combine():
    a, b = wall.normal_from_angles(-10.0, 1.0), wall.normal_from_angles(-13.0, 2.0)
    n, sd = wall.combine([(a, (3.0, 1.0)), (b, (0.3, 1.0))])
    y, p = wall.normal_angles(n)
    w1, w2 = 1 / 3.0**2, 1 / 0.3**2
    assert y == pytest.approx((-10.0 * w1 - 13.0 * w2) / (w1 + w2), abs=1e-6)
    assert p == pytest.approx(1.5, abs=1e-9)
    assert sd[1] == pytest.approx(1 / np.sqrt(2))
