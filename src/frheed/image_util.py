"""Image region extraction and Qt image conversion utilities.

Delegates pure-NumPy geometry to ``frheed.core`` while preserving backward-compatible
signatures for ``ui/`` and ``widgets/``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from frheed.core.image import get_image_shape
from frheed.core.models import EllipseRoi, LineProfileResult, LineRoi, RectRoi
from frheed.core.roi import (
    extract_ellipse_region,
    extract_line_profile,
    extract_rect_region,
)

if TYPE_CHECKING:
    from PyQt6 import QtGui

ImageArray = npt.NDArray[np.generic]


def qimage_to_ndarray(image: QtGui.QImage) -> ImageArray:
    """Convert a ``QImage`` to a numpy array."""
    if (image_bits := image.bits()) is None:
        raise ValueError("Image contains no data")

    width = image.width()
    height = image.height()
    depth = image.depth() // 8  # bits to bytes

    image_bytes = image_bits.asstring(image.sizeInBytes())
    image_array: ImageArray = np.frombuffer(image_bytes, dtype=np.uint8).reshape(
        (height, width, depth)
    )
    return image_array


def _clamp_box_min_span(
    image: ImageArray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> tuple[int, int, int, int]:
    height, width, _ = get_image_shape(image)
    xmin, xmax = sorted((int(x1), int(x2)))
    ymin, ymax = sorted((int(y1), int(y2)))
    xmin = max(0, min(width - 1, xmin))
    ymin = max(0, min(height - 1, ymin))
    xmax = max(xmin + 1, min(width, xmax))
    ymax = max(ymin + 1, min(height, ymax))
    return xmin, ymin, xmax, ymax


def get_rectangle_region(image: ImageArray, x1: int, y1: int, x2: int, y2: int) -> ImageArray:
    """Return the region of an image bound by a rectangle in sensor pixel coordinates."""
    xmin, ymin, xmax, ymax = _clamp_box_min_span(image, x1, y1, x2, y2)
    roi = RectRoi(roi_id="rect", x1=float(xmin), y1=float(ymin), x2=float(xmax), y2=float(ymax))
    return extract_rect_region(image, roi)


def get_ellipse_region(
    image: ImageArray, x1: int, y1: int, x2: int, y2: int
) -> np.ma.MaskedArray[Any, np.dtype[Any]]:
    """Return the masked region of an image bound by an ellipse."""
    xmin, ymin, xmax, ymax = _clamp_box_min_span(image, x1, y1, x2, y2)
    roi = EllipseRoi(
        roi_id="ellipse", x1=float(xmin), y1=float(ymin), x2=float(xmax), y2=float(ymax)
    )
    return extract_ellipse_region(image, roi)


def get_line_region(
    image: ImageArray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    thickness: int = 1,
) -> np.ma.MaskedArray[Any, np.dtype[Any]]:
    """Return the bounding region of an image with pixels off the directed line masked out.

    Preserves exact ``(x1, y1) -> (x2, y2)`` orientation (including negative slopes) and
    uses ``(x, y) = (col, row)`` sensor coordinates without swapping axes on non-square images.
    """
    height, width, _channels = get_image_shape(image)
    if thickness < 1:
        raise ValueError(f"thickness must be >= 1, got {thickness!r}")

    # Inclusive bounding box containing both endpoints, clamped to valid sensor indices
    x0 = max(0, min(width - 1, min(int(x1), int(x2))))
    y0 = max(0, min(height - 1, min(int(y1), int(y2))))
    x_end = max(x0 + 1, min(width, max(int(x1), int(x2)) + 1))
    y_end = max(y0 + 1, min(height, max(int(y1), int(y2)) + 1))

    region = np.array(image[y0:y_end, x0:x_end], copy=True)

    xs = np.arange(x0, x_end, dtype=np.float64)
    ys = np.arange(y0, y_end, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)

    dx = float(x2 - x1)
    dy = float(y2 - y1)
    len_sq = dx * dx + dy * dy
    if len_sq == 0.0:
        dist = np.hypot(grid_x - float(x1), grid_y - float(y1))
    else:
        t = np.clip(((grid_x - float(x1)) * dx + (grid_y - float(y1)) * dy) / len_sq, 0.0, 1.0)
        proj_x = float(x1) + t * dx
        proj_y = float(y1) + t * dy
        dist = np.hypot(grid_x - proj_x, grid_y - proj_y)

    half_thick = max(0.5 * float(thickness), 0.5)
    mask_2d = dist > half_thick
    if region.ndim == 3:
        mask: npt.NDArray[np.bool_] = np.broadcast_to(
            mask_2d[:, :, np.newaxis], region.shape
        ).copy()
    else:
        mask = mask_2d

    return np.ma.MaskedArray(region, mask=mask)


def get_line_profile(
    image: ImageArray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width_px: float = 1.0,
) -> LineProfileResult:
    """Sample a directed 1D line profile using ``frheed.core.roi.extract_line_profile``."""
    roi = LineRoi(
        roi_id="line",
        x1=float(x1),
        y1=float(y1),
        x2=float(x2),
        y2=float(y2),
        width_px=float(width_px),
    )
    return extract_line_profile(image, roi)


__all__ = [
    "ImageArray",
    "get_ellipse_region",
    "get_image_shape",
    "get_line_profile",
    "get_line_region",
    "get_rectangle_region",
    "qimage_to_ndarray",
]
