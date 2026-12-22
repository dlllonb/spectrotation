"""Camera model for the site photos: focal length and radial lens distortion.

Pixels are full-frame and upright (EXIF orientation applied, as `io.load` does). The model is
    u = f * x * (1 + k1 r^2 + k2 r^4) + c,   x = (X/Z, Y/Z),  r^2 = |x|^2,
with c the image centre unless given. The angle between the string and the spot row hardly depends on f; the lens
distortion matters at the 0.001 deg level, so use the preset for your lens (or measure k1 once in the lab).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Camera:
    f_px: float  # focal length in pixels (focal length / pixel pitch)
    k1: float = 0.0
    k2: float = 0.0
    cx: float | None = None  # principal point; None = image centre
    cy: float | None = None
    k1_err: float = 0.1  # relative uncertainty of k1 and k2 (0.1 = 10 %), used for the lens term of the error budget
    name: str = ""

    def centre(self, size) -> np.ndarray:
        """Principal point for an image of size (width, height)."""
        w, h = size
        c = np.array([w / 2.0 if self.cx is None else self.cx, h / 2.0 if self.cy is None else self.cy])
        if abs(c[0] - w / 2) > 0.1 * w or abs(c[1] - h / 2) > 0.1 * h:
            raise ValueError(
                f"the camera's principal point ({c[0]:.0f}, {c[1]:.0f}) is far from the centre of this {w}x{h} photo: "
                "was it measured on photos of the other orientation (portrait vs landscape)? Photos are used upright; "
                "remove cx and cy from the camera file (the image centre is then used) or measure them on "
                "upright photos"
            )
        return c

    def undistort(self, uv, size, scale: float = 1.0) -> np.ndarray:
        """Pixels -> undistorted normalised coordinates (X/Z, Y/Z). `scale` multiplies k1 and k2 (for the budget)."""
        k1, k2 = self.k1 * scale, self.k2 * scale
        xd = (np.atleast_2d(np.asarray(uv, float)) - self.centre(size)) / self.f_px
        x = xd.copy()
        for _ in range(30):
            r2 = (x**2).sum(-1, keepdims=True)
            x = xd / (1 + k1 * r2 + k2 * r2**2)
        return x

    def distort(self, x, size) -> np.ndarray:
        """Undistorted normalised coordinates -> pixels."""
        x = np.atleast_2d(np.asarray(x, float))
        r2 = (x**2).sum(-1, keepdims=True)
        return x * (1 + self.k1 * r2 + self.k2 * r2**2) * self.f_px + self.centre(size)

    def to_json(self, path):
        with open(path, "w") as fh:
            json.dump(asdict(self), fh, indent=1)


# Lenses used so far (Canon EOS RP, 5.76 um pixels). k from the lab calibrations of 12-14 (50 mm) and 12-17 (16 mm).
PRESETS = {
    "eos-rp-50mm": Camera(f_px=8784.6, k1=0.04246, name="Canon EOS RP + RF 50 mm F1.8 (12-14 lab calibration)"),
    "eos-rp-16mm": Camera(f_px=2874.9, k1=0.0012156, k2=0.00013181, name="Canon EOS RP + RF 16 mm F2.8 (12-17 bundle)"),
}


def load_camera(spec) -> Camera:
    """A preset name, a JSON file written by Camera.to_json, or 'f_mm/pixel_um' (e.g. '50/5.76', no distortion)."""
    if isinstance(spec, Camera):
        return spec
    spec = str(spec)
    if spec in PRESETS:
        return PRESETS[spec]
    if "/" in spec and not spec.lower().endswith(".json"):
        f_mm, pix_um = (float(v) for v in spec.split("/"))
        return Camera(f_px=f_mm * 1000.0 / pix_um, name=f"{f_mm:g} mm lens, {pix_um:g} um pixels, no distortion")
    with open(spec) as fh:
        return Camera(**json.load(fh))
