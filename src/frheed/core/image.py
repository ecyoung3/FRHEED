"""Image shape, grayscale conversion, normalization, and cached colormap LUT utilities."""

import functools
from typing import Any

import numpy as np
import numpy.typing as npt

# ITU-R BT.601 luma weights (Y' = 0.299 R + 0.587 G + 0.114 B), matching OpenCV
# cv2.COLOR_RGB2GRAY and cv2.COLOR_BGR2GRAY.
_BT601_R: float = 0.299
_BT601_G: float = 0.587
_BT601_B: float = 0.114

# Anchor RGB tuples (0..255) evenly spaced along [0, 1] for built-in colormaps.
# Derived from Matplotlib's standard perceptually uniform and diverging maps.
_COLORMAP_ANCHORS: dict[str, tuple[tuple[int, int, int], ...]] = {
    "gray": (
        (0, 0, 0),
        (255, 255, 255),
    ),
    "viridis": (
        (68, 1, 84),
        (72, 40, 120),
        (62, 74, 137),
        (49, 104, 142),
        (38, 130, 142),
        (31, 158, 137),
        (53, 183, 121),
        (109, 205, 89),
        (180, 222, 44),
        (253, 231, 37),
    ),
    "inferno": (
        (0, 0, 4),
        (27, 12, 65),
        (74, 12, 107),
        (120, 28, 109),
        (165, 44, 96),
        (207, 68, 70),
        (237, 105, 37),
        (251, 155, 6),
        (247, 209, 61),
        (252, 255, 164),
    ),
    "plasma": (
        (13, 8, 135),
        (70, 3, 159),
        (114, 1, 168),
        (156, 23, 158),
        (189, 55, 134),
        (216, 87, 107),
        (237, 121, 83),
        (251, 159, 58),
        (253, 202, 38),
        (240, 249, 33),
    ),
    "magma": (
        (0, 0, 4),
        (24, 15, 61),
        (68, 15, 118),
        (114, 31, 129),
        (158, 47, 127),
        (205, 64, 113),
        (241, 96, 93),
        (253, 150, 104),
        (254, 201, 141),
        (252, 253, 191),
    ),
    "cividis": (
        (0, 32, 77),
        (0, 51, 111),
        (57, 72, 107),
        (87, 92, 109),
        (112, 113, 115),
        (138, 135, 121),
        (166, 157, 117),
        (196, 181, 108),
        (228, 207, 91),
        (253, 234, 69),
    ),
    "Spectral": (
        (158, 1, 66),
        (213, 62, 79),
        (244, 109, 67),
        (253, 174, 97),
        (254, 224, 139),
        (255, 255, 191),
        (230, 245, 152),
        (171, 221, 164),
        (102, 194, 165),
        (50, 136, 189),
        (94, 79, 162),
    ),
    "hot": (
        (11, 0, 0),
        (135, 0, 0),
        (255, 0, 0),
        (255, 128, 0),
        (255, 255, 0),
        (255, 255, 255),
    ),
    "turbo": (
        (48, 18, 59),
        (69, 91, 205),
        (62, 155, 254),
        (24, 214, 203),
        (70, 247, 132),
        (162, 252, 60),
        (225, 221, 55),
        (254, 166, 49),
        (240, 91, 18),
        (196, 37, 3),
        (122, 4, 3),
    ),
}

_COLORMAP_ALIASES: dict[str, str] = {
    "grey": "gray",
    "Greys": "gray",
    "spectral": "Spectral",
}


def get_image_shape(image: npt.NDArray[Any]) -> tuple[int, int, int]:
    """Return ``(height, width, channels)`` in pixels for a 2D or 3D image array.

    Args:
        image: 2D monochrome or 3D multi-channel image array.

    Returns:
        Tuple ``(height, width, channels)`` with ``channels == 1`` for 2D arrays.

    Raises:
        TypeError: If the array does not have 2 or 3 dimensions.
    """
    if image.ndim == 2:
        height, width = image.shape
        return (int(height), int(width), 1)
    if image.ndim == 3:
        height, width, channels = image.shape
        return (int(height), int(width), int(channels))
    raise TypeError(f"Image with shape {image.shape} has unsupported number of dimensions")


def to_grayscale(array: npt.NDArray[Any], *, bgr: bool = False) -> npt.NDArray[Any]:
    """Convert an image array to 2D monochrome intensity using ITU-R BT.601 luma weights.

    Supports 2D monochrome arrays (returned unchanged), 3D single-channel arrays, and
    3- or 4-channel RGB/RGBA (or BGR when ``bgr=True``) arrays.

    Args:
        array: Input 2D or 3D image array.
        bgr: If True, interpret 3/4-channel input as BGR(A) rather than RGB(A).

    Returns:
        2D monochrome array preserving the input dtype.

    Raises:
        TypeError: If ``array`` does not have 2 or 3 dimensions.
        ValueError: If a 3D array does not have 1, 3, or 4 channels.
    """
    _height, _width, channels = get_image_shape(array)
    if array.ndim == 2:
        return array
    if channels == 1:
        return array[:, :, 0]
    if channels not in (3, 4):
        raise ValueError(
            f"Expected 1, 3, or 4 channels for grayscale conversion, got shape {array.shape}"
        )

    f_arr = array.astype(np.float64, copy=False)
    if bgr:
        gray = _BT601_B * f_arr[:, :, 0] + _BT601_G * f_arr[:, :, 1] + _BT601_R * f_arr[:, :, 2]
    else:
        gray = _BT601_R * f_arr[:, :, 0] + _BT601_G * f_arr[:, :, 1] + _BT601_B * f_arr[:, :, 2]

    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        out_int: npt.NDArray[Any] = np.clip(np.rint(gray), info.min, info.max).astype(array.dtype)
        return out_int
    out_float: npt.NDArray[Any] = gray.astype(array.dtype, copy=False)
    return out_float


def normalize_uint8(
    arr: npt.NDArray[Any],
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> npt.NDArray[np.uint8]:
    """Normalize an array into ``[0, 255]`` as ``uint8`` without mutating the input.

    Safe on empty, constant, all-zero, and non-finite arrays. When ``arr`` is already
    ``uint8`` and neither ``min_val`` nor ``max_val`` is specified, a copy of ``arr``
    is returned unchanged.

    Args:
        arr: Input numeric array of any shape.
        min_val: Optional lower bound mapped to ``0``; defaults to minimum finite value.
        max_val: Optional upper bound mapped to ``255``; defaults to maximum finite value.

    Returns:
        Normalized ``uint8`` array with the same shape as ``arr``.
    """
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.uint8)

    if arr.dtype == np.uint8 and min_val is None and max_val is None:
        return np.array(arr, dtype=np.uint8, copy=True)

    work = np.asarray(arr, dtype=np.float64)
    finite_mask = np.isfinite(work)
    if not np.any(finite_mask):
        return np.zeros(arr.shape, dtype=np.uint8)

    lo = np.min(work[finite_mask]) if min_val is None else min_val
    hi = np.max(work[finite_mask]) if max_val is None else max_val

    span = hi - lo
    if not np.isfinite(span) or span <= 0:
        return np.zeros(arr.shape, dtype=np.uint8)

    clean = np.where(finite_mask, work, lo)
    scaled = np.clip((clean - lo) * (255.0 / span), 0, 255)
    return np.rint(scaled).astype(np.uint8)


def list_builtin_colormaps() -> tuple[str, ...]:
    """Return the tuple of built-in colormap names."""
    return tuple(_COLORMAP_ANCHORS.keys())


@functools.lru_cache(maxsize=64)
def build_colormap_lut(name: str = "viridis", *, bgr: bool = False) -> npt.NDArray[np.uint8]:
    """Build and cache a read-only ``(256, 3)`` ``uint8`` RGB (or BGR) colormap LUT.

    Args:
        name: Built-in colormap name or alias (e.g. ``"viridis"``, ``"inferno"``, ``"gray"``).
        bgr: If True, return BGR channel ordering instead of RGB.

    Returns:
        Read-only ``(256, 3)`` ``uint8`` lookup table.

    Raises:
        ValueError: If ``name`` is not a recognized built-in colormap.
    """
    canonical = _COLORMAP_ALIASES.get(name, name)
    if canonical not in _COLORMAP_ANCHORS:
        raise ValueError(
            f"Unknown built-in colormap {name!r}; available: {sorted(_COLORMAP_ANCHORS)}"
        )

    anchors = np.asarray(_COLORMAP_ANCHORS[canonical], dtype=np.float64)
    anchor_x = np.linspace(0, 255, anchors.shape[0], dtype=np.float64)
    lut_x = np.arange(256, dtype=np.float64)

    lut = np.empty((256, 3), dtype=np.uint8)
    for ch in range(3):
        interp = np.interp(lut_x, anchor_x, anchors[:, ch])
        lut[:, ch] = np.clip(np.rint(interp), 0, 255).astype(np.uint8)

    if bgr:
        lut = lut[:, ::-1].copy()

    lut.setflags(write=False)
    return lut


def apply_colormap_lut(
    gray: npt.NDArray[Any],
    name: str = "viridis",
    *,
    bgr: bool = False,
) -> npt.NDArray[np.uint8]:
    """Apply a cached 256-entry colormap LUT to a 2D image via NumPy indexing.

    Args:
        gray: 2D monochrome (or 3D color, converted to grayscale) image array.
        name: Built-in colormap name (e.g. ``"viridis"``, ``"inferno"``, ``"Spectral"``).
        bgr: If True, return BGR channel order instead of RGB.

    Returns:
        Array of shape ``(height, width, 3)`` with dtype ``uint8``.

    Raises:
        TypeError: If ``gray`` does not have 2 or 3 dimensions.
        ValueError: If ``name`` is not a recognized built-in colormap.
    """
    if gray.ndim == 3:
        gray = to_grayscale(gray)
    elif gray.ndim != 2:
        raise TypeError(f"Expected 2D grayscale image, got shape {gray.shape}")

    gray_u8 = gray if gray.dtype == np.uint8 else normalize_uint8(gray)
    lut = build_colormap_lut(name, bgr=bgr)
    result: npt.NDArray[np.uint8] = lut[gray_u8]
    return result
