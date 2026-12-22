"""Assorted image processing operations.

Delegates core normalization, grayscale conversion, and LUT colormapping to
``frheed.core.image`` with cached colormap lookup tables.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from frheed.core.image import (
    build_colormap_lut,
    list_builtin_colormaps,
    normalize_uint8,
)
from frheed.core.image import (
    to_grayscale as _core_to_grayscale,
)

if TYPE_CHECKING:
    from PyQt6.QtGui import QImage, QPixmap

logger = logging.getLogger(__name__)


def normalize(arr: npt.NDArray[Any]) -> npt.NDArray[np.uint8]:
    """Normalize a numpy array into ``[0, 255]`` as ``uint8`` without mutating ``arr``."""
    return normalize_uint8(arr)


@lru_cache(maxsize=64)
def _get_cached_cmap_lut(cmap_name: str, *, bgr_order: bool) -> npt.NDArray[np.uint8]:
    """Build and cache a read-only ``(256, 3)`` ``uint8`` colormap lookup table."""
    try:
        from matplotlib import colormaps as mpl_colormaps  # noqa: PLC0415

        cmap = mpl_colormaps[cmap_name]
        sample_points = np.linspace(0.0, 1.0, 256, dtype=np.float64)
        rgba = np.asarray(cmap(sample_points, bytes=True), dtype=np.uint8)
        rgb = rgba[:, :3]
        lut = rgb[:, ::-1].copy() if bgr_order else rgb.copy()
        lut.setflags(write=False)
        return lut
    except (ImportError, KeyError):
        return build_colormap_lut(cmap_name, bgr=bgr_order)


def apply_cmap(
    arr: npt.NDArray[Any],
    cmap_name: str,
    bgr_order: bool = False,  # noqa: FBT001, FBT002 - legacy public signature
) -> npt.NDArray[np.uint8]:
    """Apply a named colormap to a single-channel image using a cached 256-entry LUT.

    Returns an ``(h, w, 3)`` ``uint8`` array in RGB (or BGR if ``bgr_order=True``).
    """
    gray = _core_to_grayscale(arr) if arr.ndim == 3 else arr
    arr_u8 = gray if gray.dtype == np.uint8 else normalize_uint8(gray)
    lut = _get_cached_cmap_lut(cmap_name, bgr_order=bgr_order)
    result: npt.NDArray[np.uint8] = lut[arr_u8]
    return result


def to_grayscale(array: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Convert a 3-channel BGR or 4-channel RGBA image to 2D monochrome intensity."""
    is_bgr = array.ndim == 3 and array.shape[-1] == 3
    return _core_to_grayscale(array, bgr=is_bgr)


def ndarray_to_qimage(array: npt.NDArray[Any]) -> QImage:
    """Convert an RGB888 numpy array to a ``QImage``."""
    from PyQt6.QtGui import QImage as _QImage  # noqa: PLC0415

    contig = np.ascontiguousarray(array)
    h, w = contig.shape[0:2]
    bytes_per_line = int(contig.strides[0])
    return _QImage(contig.data, w, h, bytes_per_line, _QImage.Format.Format_RGB888).copy()


def ndarray_to_qpixmap(array: npt.NDArray[Any]) -> QPixmap:
    """Convert a numpy array to a ``QPixmap``."""
    from PyQt6.QtGui import QPixmap as _QPixmap  # noqa: PLC0415

    return _QPixmap(ndarray_to_qimage(array))


def column_to_image(column: npt.NDArray[Any] | list[Any]) -> npt.NDArray[Any]:
    """Convert a 1D column vector into an inverted 2D ``(H, 1)`` image column."""
    col_arr = np.asarray(column)
    return col_arr[::-1, np.newaxis]


def extend_image(image: npt.NDArray[Any], new_col: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Append a new column onto the right side of a 2D kymograph image."""
    h = int(image.shape[0])
    if new_col.size != h:
        logger.warning(
            "Image height %d does not match incoming column height %d; starting new column",
            h,
            new_col.size,
        )
        return column_to_image(new_col)

    return np.append(image, column_to_image(new_col), axis=1)


def get_valid_colormaps() -> list[str]:
    """Return available colormap names."""
    try:
        from matplotlib import colormaps as mpl_colormaps  # noqa: PLC0415

        return list(mpl_colormaps)
    except ImportError:
        return list(list_builtin_colormaps())
