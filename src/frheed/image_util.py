"""Image region extraction and Qt image conversion utilities.

Delegates ROI geometry to ``frheed.core.roi`` while preserving backward-compatible
signatures for ``ui/`` and ``widgets/``.
"""

from typing import Any

import numpy as np
import numpy.typing as npt
from PyQt6 import QtGui

from frheed.core import image, models, roi

ImageArray = npt.NDArray[np.generic]

get_image_shape = image.get_image_shape


def qimage_to_ndarray(qimg: QtGui.QImage) -> ImageArray:
    """Convert a ``QImage`` to a numpy array.

    Args:
        qimg: Source ``QtGui.QImage``.

    Returns:
        NumPy array of shape ``(height, width, bytes_per_pixel)`` with dtype ``uint8``.

    Raises:
        ValueError: If ``qimg`` contains no backing pixel buffer.
    """
    if (image_bits := qimg.bits()) is None:
        raise ValueError("Image contains no data")

    width = qimg.width()
    height = qimg.height()
    depth = qimg.depth() // 8  # bits to bytes

    image_bytes = image_bits.asstring(qimg.sizeInBytes())
    image_array: ImageArray = np.frombuffer(image_bytes, dtype=np.uint8).reshape(
        (height, width, depth)
    )
    return image_array


def _clamp_box_min_span(
    img: ImageArray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> tuple[int, int, int, int]:
    height, width, _ = image.get_image_shape(img)
    xmin, xmax = sorted((int(x1), int(x2)))
    ymin, ymax = sorted((int(y1), int(y2)))
    xmin = max(0, min(width - 1, xmin))
    ymin = max(0, min(height - 1, ymin))
    xmax = max(xmin + 1, min(width, xmax))
    ymax = max(ymin + 1, min(height, ymax))
    return xmin, ymin, xmax, ymax


def get_rectangle_region(img: ImageArray, x1: int, y1: int, x2: int, y2: int) -> ImageArray:
    """Return the region of an image bound by a rectangle in sensor pixel coordinates.

    Args:
        img: 2D or 3D image array.
        x1: First corner x-coordinate in pixels.
        y1: First corner y-coordinate in pixels.
        x2: Opposite corner x-coordinate in pixels.
        y2: Opposite corner y-coordinate in pixels.

    Returns:
        Contiguous copy of the clamped rectangular sub-array.
    """
    xmin, ymin, xmax, ymax = _clamp_box_min_span(img, x1, y1, x2, y2)
    rect = roi.RectRoi(roi_id="rect", x1=xmin, y1=ymin, x2=xmax, y2=ymax)
    return roi.extract_rect_region(img, rect)


def get_ellipse_region(
    img: ImageArray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> np.ma.MaskedArray[Any, np.dtype[Any]]:
    """Return the masked region of an image bound by an ellipse.

    Args:
        img: 2D or 3D image array.
        x1: First bounding-box corner x-coordinate in pixels.
        y1: First bounding-box corner y-coordinate in pixels.
        x2: Opposite bounding-box corner x-coordinate in pixels.
        y2: Opposite bounding-box corner y-coordinate in pixels.

    Returns:
        ``numpy.ma.MaskedArray`` with pixels outside the ellipse masked out.
    """
    xmin, ymin, xmax, ymax = _clamp_box_min_span(img, x1, y1, x2, y2)
    ellipse = roi.EllipseRoi(roi_id="ellipse", x1=xmin, y1=ymin, x2=xmax, y2=ymax)
    return roi.extract_ellipse_region(img, ellipse)


def get_line_region(
    img: ImageArray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    thickness: int = 1,
) -> np.ma.MaskedArray[Any, np.dtype[Any]]:
    """Return the bounding region of an image with pixels off the directed line masked out.

    Preserves exact ``(x1, y1) -> (x2, y2)`` orientation (including negative slopes) and
    uses ``(x, y) = (col, row)`` sensor coordinates without swapping axes on non-square images.

    Args:
        img: 2D or 3D image array.
        x1: Start x-coordinate in pixels.
        y1: Start y-coordinate in pixels.
        x2: End x-coordinate in pixels.
        y2: End y-coordinate in pixels.
        thickness: Line thickness in pixels (``>= 1``).

    Returns:
        ``numpy.ma.MaskedArray`` over the inclusive bounding box with off-line pixels masked.

    Raises:
        ValueError: If ``thickness < 1``.
    """
    height, width, _channels = image.get_image_shape(img)
    if thickness < 1:
        raise ValueError(f"thickness must be >= 1, got {thickness!r}")

    # Inclusive bounding box containing both endpoints, clamped to valid sensor indices
    x0 = max(0, min(width - 1, min(int(x1), int(x2))))
    y0 = max(0, min(height - 1, min(int(y1), int(y2))))
    x_end = max(x0 + 1, min(width, max(int(x1), int(x2)) + 1))
    y_end = max(y0 + 1, min(height, max(int(y1), int(y2)) + 1))

    region = np.array(img[y0:y_end, x0:x_end], copy=True)

    xs = np.arange(x0, x_end, dtype=np.float64)
    ys = np.arange(y0, y_end, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)

    dx = x2 - x1
    dy = y2 - y1
    len_sq = dx * dx + dy * dy
    if len_sq == 0:
        dist = np.hypot(grid_x - x1, grid_y - y1)
    else:
        t = np.clip(((grid_x - x1) * dx + (grid_y - y1) * dy) / len_sq, 0, 1)
        proj_x = x1 + t * dx
        proj_y = y1 + t * dy
        dist = np.hypot(grid_x - proj_x, grid_y - proj_y)

    half_thick = max(0.5 * thickness, 0.5)
    mask_2d = dist > half_thick
    if region.ndim == 3:
        mask: npt.NDArray[np.bool_] = np.broadcast_to(
            mask_2d[:, :, np.newaxis], region.shape
        ).copy()
    else:
        mask = mask_2d

    return np.ma.MaskedArray(region, mask=mask)


def get_line_profile(
    img: ImageArray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width_px: float = 1.0,
) -> models.LineProfileResult:
    """Sample a directed 1D line profile using ``frheed.core.roi.extract_line_profile``.

    Args:
        img: 2D or 3D image array.
        x1: Start x-coordinate in pixels.
        y1: Start y-coordinate in pixels.
        x2: End x-coordinate in pixels.
        y2: End y-coordinate in pixels.
        width_px: Perpendicular averaging strip width in pixels (``>= 1.0``).

    Returns:
        ``LineProfileResult`` containing sample positions and intensities.
    """
    line = roi.LineRoi(
        roi_id="line",
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        width_px=width_px,
    )
    return roi.extract_line_profile(img, line)


__all__ = [
    "ImageArray",
    "get_ellipse_region",
    "get_image_shape",
    "get_line_profile",
    "get_line_region",
    "get_rectangle_region",
    "qimage_to_ndarray",
]
