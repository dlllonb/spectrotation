"""The reference direction: the chord between two fixed targets.

In practice the targets are FARO-measured points (e.g. SMR nests) visible in the photo. Their image positions are
given per photo (clicked, or detected). Without 3-D coordinates they are assumed to lie on the screen plane, or a
known distance in front of it (`depth_mm`); with FARO coordinates in the camera frame they are used directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Model


@dataclass
class Targets:
    """Two reference points, left (A) and right (B), in one photo."""

    pix: np.ndarray | None = None  # (2, 2) image positions, full-frame px
    points_mm: np.ndarray | None = None  # (2, 3) camera-frame positions, if known
    depth_mm: float | tuple = 0.0  # distance in front of the screen plane (pixel targets only), one or per target
    pix_err: float = 0.0  # 1-sigma error of each pixel target's position (px; e.g. picked by eye), for the budget
    wall_err_deg: float | None = None  # v0.1.5: the joint wall model's uncertainty on THIS chord's angle (jackknife)
    depth_err_mm: float | None = None  # 1-sigma error of each target's depth (mm, independent); None: the budget default

    @classmethod
    def from_pixels(cls, a, b, depth_mm=0.0, pix_err=0.0) -> "Targets":
        """Targets given as full-frame pixel positions; depth_mm: their distance in front of the screen plane;
        pix_err: the 1-sigma error of each position (px)."""
        return cls(pix=np.array([a, b], float), depth_mm=depth_mm, pix_err=float(pix_err))

    @classmethod
    def from_points(cls, a, b) -> "Targets":
        """Targets given as 3-D points (mm, camera frame)."""
        return cls(points_mm=np.array([a, b], float))

    def points(self, model: Model) -> np.ndarray:
        """The two targets as 3-D points (mm, camera frame)."""
        if self.points_mm is not None:
            return self.points_mm
        r = model.rays(self.pix)
        dist = model.d - np.broadcast_to(np.asarray(self.depth_mm, float), (2,))
        return r * (dist / (r @ model.n))[:, None]

    def direction(self, model: Model) -> np.ndarray:
        """Unit vector from A to B."""
        P = self.points(model)
        v = P[1] - P[0]
        return v / np.linalg.norm(v)

    def separation_m(self, model: Model) -> float:
        """Distance between the two targets (m)."""
        P = self.points(model)
        return float(np.linalg.norm(P[1] - P[0]) / 1000)
