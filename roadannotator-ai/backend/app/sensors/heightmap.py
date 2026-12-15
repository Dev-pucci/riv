"""Orthographic image geometry and the Segments.ai `rgb16` height map.

Official definition: an opaque 8-bit RGB PNG; z = offset + (R * 256 + G) * scale;
blue 255 = measured, 128 = filled, 0 = no data. The height map shares the ortho image's `corners`
(columns run top_left -> top_right, rows run top_left -> bottom_left); pixel dimensions may differ.
"""
import io

import numpy as np
from PIL import Image

MAX_PIXELS = 120_000_000
BLUE_MEASURED, BLUE_FILLED, BLUE_NONE = 255, 128, 0


class HeightMapError(ValueError):
    pass


def load_png_rgb(data: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(data))
        fmt, mode, (w, h) = img.format, img.mode, img.size
    except Exception as exc:
        raise HeightMapError(f"Not a readable image ({type(exc).__name__}).") from None
    if fmt != "PNG":
        raise HeightMapError(f"A height map must be a PNG (this is {fmt}); JPEG would corrupt the packed values.")
    if mode != "RGB":
        raise HeightMapError(f"A height map must be opaque 8-bit RGB (this is mode {mode}).")
    if w * h > MAX_PIXELS:
        raise HeightMapError("The image is too large to decode safely.")
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def decode_rgb16(rgb: np.ndarray, offset: float, scale: float) -> tuple[np.ndarray, dict]:
    """Returns (z grid float32 with NaN where there is no data, statistics)."""
    if scale <= 0:
        raise HeightMapError("scale must be positive.")
    r, g, b = (rgb[..., i].astype(np.int64) for i in range(3))
    z = (offset + (r * 256 + g) * scale).astype(np.float32)
    measured, filled, none = b == BLUE_MEASURED, b == BLUE_FILLED, b == BLUE_NONE
    unexpected = ~(measured | filled | none)
    z[none | unexpected] = np.nan
    valid = ~np.isnan(z)
    stats = {
        "shape": [int(rgb.shape[0]), int(rgb.shape[1])],
        "measured_fraction": round(float(measured.mean()), 4),
        "filled_fraction": round(float(filled.mean()), 4),
        "no_data_fraction": round(float(none.mean()), 4),
        "unexpected_blue_values": int(unexpected.sum()),
        "z_min": round(float(np.nanmin(z)), 3) if valid.any() else None,
        "z_max": round(float(np.nanmax(z)), 3) if valid.any() else None,
    }
    return z, stats


def encode_height(z: np.ndarray, offset: float, scale: float, filled: np.ndarray | None = None) -> np.ndarray:
    """Documented encoder (used to build test fixtures). NaN cells become blue 0."""
    z = np.asarray(z, float)
    valid = ~np.isnan(z)
    value = np.where(valid, np.round((np.where(valid, z, 0) - offset) / scale), 0).astype(np.int64)
    if (value < 0).any() or (value > 65535).any():
        raise HeightMapError("Heights do not fit 0..65535 with this offset and scale.")
    rgb = np.zeros(z.shape + (3,), np.uint8)
    rgb[..., 0], rgb[..., 1] = value // 256, value % 256
    blue = np.where(valid, BLUE_MEASURED, BLUE_NONE)
    if filled is not None:
        blue = np.where(valid & filled, BLUE_FILLED, blue)
    rgb[..., 2] = blue
    return rgb


class OrthoGeometry:
    """Maps world XY to image UV using the four documented corners (rectangle or parallelogram)."""

    def __init__(self, corners: dict):
        g = lambda k: np.array([float(corners[k]["x"]), float(corners[k]["y"])])
        self.tl, self.tr, self.bl, self.br = g("top_left"), g("top_right"), g("bottom_left"), g("bottom_right")
        self.u, self.v = self.tr - self.tl, self.bl - self.tl
        det = self.u[0] * self.v[1] - self.u[1] * self.v[0]
        if abs(det) < 1e-9:
            raise HeightMapError("The ortho corners are degenerate.")
        self._inv = np.linalg.inv(np.column_stack([self.u, self.v]))
        scale = max(np.linalg.norm(self.u), np.linalg.norm(self.v))
        self.parallelogram_error = float(np.linalg.norm(self.br - (self.tr + self.bl - self.tl)) / scale)

    @property
    def size_m(self) -> tuple[float, float]:
        return float(np.linalg.norm(self.u)), float(np.linalg.norm(self.v))

    def world_to_st(self, xy) -> np.ndarray:
        d = np.asarray(xy, float) - self.tl
        return d @ self._inv.T

    def contains(self, xy, margin: float = 0.0) -> np.ndarray:
        st = self.world_to_st(xy)
        return np.all((st >= -margin) & (st <= 1 + margin), axis=-1)

    def pixel_center_to_world(self, col, row, width: int, height: int) -> np.ndarray:
        s, t = (np.asarray(col, float) + 0.5) / width, (np.asarray(row, float) + 0.5) / height
        return self.tl + np.outer(s, self.u) + np.outer(t, self.v)

    def sample(self, z_grid: np.ndarray, xy) -> np.ndarray:
        """Nearest-cell height at world XY; NaN outside the tile or on no-data cells."""
        xy = np.atleast_2d(np.asarray(xy, float))
        st = self.world_to_st(xy)
        h, w = z_grid.shape
        inside = np.all((st >= 0) & (st < 1), axis=1)
        col = np.clip((st[:, 0] * w).astype(int), 0, w - 1)
        row = np.clip((st[:, 1] * h).astype(int), 0, h - 1)
        return np.where(inside, z_grid[row, col], np.nan)
