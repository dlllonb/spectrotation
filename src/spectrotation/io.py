"""Loading photos.

Pixel convention everywhere in the package: (x, y) in the camera's FULL native frame (e.g. 6240 x 4160), y down.
A photo saved at a smaller size (re-exported, resized) is measured in its own pixels and the positions are scaled to
the full frame per axis; pixel data are never resampled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CLIP_LEVEL = 250  # a pixel is clipped (saturated) when any channel reaches this (8-bit)


@dataclass
class Photo:
    """One photo: RGB float32 image in its own pixels, and how its pixels map to the full frame."""

    path: Path
    rgb: np.ndarray  # (h, w, 3) float32, native pixels
    scale: tuple[float, float]  # full-frame px per native px (sx, sy); (1, 1) for a native-size photo
    time: str | None = None  # EXIF DateTimeOriginal
    meta: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        """Photo name (file stem)."""
        return self.path.stem

    @property
    def resaved(self) -> bool:
        """True if the photo isn't at the camera's native size (re-saved / resized: lower effective resolution)."""
        return not np.allclose(self.scale, 1.0)

    def laser(self, channel: str = "green") -> np.ndarray:
        """Laser signal image: the laser colour minus the mean of the other two (neutral light cancels)."""
        r, g, b = self.rgb[..., 0], self.rgb[..., 1], self.rgb[..., 2]
        return {"green": g - 0.5 * (r + b), "red": r - 0.5 * (g + b), "blue": b - 0.5 * (r + g)}[channel]

    def clipped(self, level: int = CLIP_LEVEL) -> np.ndarray:
        """Boolean mask of saturated pixels (any channel at or above `level`)."""
        return (self.rgb >= level).any(axis=2)

    def backlit(self, threshold: float = 7.5) -> bool:
        """True if the room lights / backlight were on (median brightness above `threshold`, 8-bit)."""
        return float(np.median(self.rgb)) > threshold

    def to_full(self, xy) -> np.ndarray:
        """Native pixel coordinates to full-frame ones."""
        return np.asarray(xy, float) * np.asarray(self.scale, float)

    def to_native(self, xy) -> np.ndarray:
        """Full-frame pixel coordinates to native ones."""
        return np.asarray(xy, float) / np.asarray(self.scale, float)


def load(path, full_size: tuple[int, int] | None = None) -> Photo:
    """Load a photo (EXIF orientation applied).

    full_size: the camera's native (width, height). Defaults to the photo's own size, i.e. assumes it is native.
    """
    path = Path(path)
    if path.suffix.lower() in RAW_SUFFIXES:
        return _load_raw(path, full_size)
    with Image.open(path) as im:
        exif = im.getexif()
        t = exif.get_ifd(0x8769).get(36867) or exif.get(306)
        im = ImageOps.exif_transpose(im)
        rgb = np.asarray(im.convert("RGB")).astype(np.float32)
    h, w = rgb.shape[:2]
    W, H = full_size if full_size is not None else (w, h)
    return Photo(path=path, rgb=rgb, scale=(W / w, H / h), time=t)


RAW_SUFFIXES = {".cr3", ".cr2", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2"}


def body_serial(path) -> str | None:
    """A short hash of the camera body's serial number from the EXIF (tells two cameras of one model apart without
    writing the serial itself into the results); None if not there."""
    import hashlib

    try:
        with Image.open(path) as im:
            s = str(im.getexif().get_ifd(0x8769).get(0xA431) or "").strip()
    except Exception:  # raw files and photos without EXIF
        return None
    return hashlib.sha256(s.encode()).hexdigest()[:8] if s else None


def _load_raw(path: Path, full_size=None) -> Photo:
    """A camera raw file, developed without in-camera sharpening, noise reduction, lens correction or compression:
    camera white balance, no auto brightness, the standard tone curve, on the same 0-255 scale as a JPEG (raw
    saturation reaches 255). The lens is NOT corrected here: a raw needs its own camera model (k1), not the one
    measured on the camera's JPEGs."""
    import rawpy

    with rawpy.imread(str(path)) as r:
        rgb = r.postprocess(use_camera_wb=True, no_auto_bright=True, output_bps=16, user_flip=None)
    rgb = rgb.astype(np.float32) / 257.0
    h, w = rgb.shape[:2]
    W, H = full_size if full_size is not None else (w, h)
    return Photo(path=path, rgb=rgb, scale=(W / w, H / h), time=None, meta=dict(raw=True))
