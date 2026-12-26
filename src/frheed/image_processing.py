"""Assorted image processing and Qt conversion operations.

Delegates core normalization, grayscale conversion, and LUT colormapping to
``frheed.core.image`` with cached colormap lookup tables.
"""

import functools
import logging
from typing import Any

import matplotlib as mpl
import numpy as np
import numpy.typing as npt
from PyQt6 import QtGui

from frheed.core import image

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=64)
def _get_cached_cmap_lut(cmap_name: str, *, bgr_order: bool) -> npt.NDArray[np.uint8]:
    """Build and cache a read-only ``(256, 3)`` ``uint8`` colormap lookup table."""
    try:
        cmap = mpl.colormaps[cmap_name]
    except KeyError:
        return image.build_colormap_lut(cmap_name, bgr=bgr_order)

    sample_points = np.linspace(0, 1, 256, dtype=np.float64)
    rgba = np.asarray(cmap(sample_points, bytes=True), dtype=np.uint8)
    rgb = rgba[:, :3]
    lut = rgb[:, ::-1].copy() if bgr_order else rgb.copy()
    lut.setflags(write=False)
    return lut


def apply_cmap(
    arr: npt.NDArray[Any],
    cmap_name: str,
    *,
    bgr_order: bool = False,
) -> npt.NDArray[np.uint8]:
    """Apply a named colormap to a single-channel image using a cached 256-entry LUT.

    Args:
        arr: 2D grayscale (or 3D color, converted to grayscale) image array.
        cmap_name: Matplotlib or built-in colormap name (e.g. ``"Spectral"``, ``"viridis"``).
        bgr_order: If True, return BGR channel order instead of RGB.

    Returns:
        ``(height, width, 3)`` ``uint8`` array in RGB (or BGR when ``bgr_order=True``).
    """
    gray = image.to_grayscale(arr) if arr.ndim == 3 else arr
    arr_u8 = gray if gray.dtype == np.uint8 else image.normalize_uint8(gray)
    lut = _get_cached_cmap_lut(cmap_name, bgr_order=bgr_order)
    result: npt.NDArray[np.uint8] = lut[arr_u8]
    return result


def to_grayscale(array: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Convert a 3-channel BGR or 4-channel RGBA image to 2D monochrome intensity.

    Args:
        array: 2D monochrome or 3D BGR/RGBA image array.

    Returns:
        2D monochrome array preserving the input dtype.
    """
    is_bgr = array.ndim == 3 and array.shape[-1] == 3
    return image.to_grayscale(array, bgr=is_bgr)


def ndarray_to_qimage(array: npt.NDArray[Any]) -> QtGui.QImage:
    """Convert an RGB888 numpy array to a ``QImage``.

    Args:
        array: 3-channel RGB888 ``uint8`` array of shape ``(height, width, 3)``.

    Returns:
        Deep-copied ``QtGui.QImage`` owning its backing buffer.
    """
    contig = np.ascontiguousarray(array)
    h, w = contig.shape[0:2]
    bytes_per_line = int(contig.strides[0])
    # QImage(buffer, ...) wraps a raw pointer without copying; .copy() transfers
    # ownership of the pixel bytes to Qt so the QImage remains valid after contig is GC'd.
    return QtGui.QImage(
        contig.data,
        w,
        h,
        bytes_per_line,
        QtGui.QImage.Format.Format_RGB888,
    ).copy()


def ndarray_to_qpixmap(array: npt.NDArray[Any]) -> QtGui.QPixmap:
    """Convert an RGB888 numpy array to a ``QPixmap``.

    Args:
        array: 3-channel RGB888 ``uint8`` array of shape ``(height, width, 3)``.

    Returns:
        ``QtGui.QPixmap`` created from ``array``.
    """
    return QtGui.QPixmap(ndarray_to_qimage(array))


def column_to_image(column: npt.NDArray[Any] | list[Any]) -> npt.NDArray[Any]:
    """Convert a 1D column vector into an inverted 2D ``(H, 1)`` image column.

    Args:
        column: 1D intensity profile vector.

    Returns:
        2D column array of shape ``(len(column), 1)`` with vertical axis inverted.
    """
    col_arr = np.asarray(column)
    return col_arr[::-1, np.newaxis]


def extend_image(img: npt.NDArray[Any], new_col: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Append a new column onto the right side of a 2D kymograph image.

    Args:
        img: Existing 2D kymograph array of shape ``(height, width)``.
        new_col: 1D incoming column vector.

    Returns:
        Extended 2D array, or a new single-column array if ``new_col.size != img.shape[0]``.
    """
    h = int(img.shape[0])
    if new_col.size != h:
        logger.warning(
            "Image height %d does not match incoming column height %d; starting new column",
            h,
            new_col.size,
        )
        return column_to_image(new_col)

    return np.append(img, column_to_image(new_col), axis=1)


def get_valid_colormaps() -> list[str]:
    """Return available Matplotlib colormap names."""
    return list(mpl.colormaps)
