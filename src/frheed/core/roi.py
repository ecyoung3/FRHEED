"""Pure-NumPy/SciPy ROI extraction, line-profile sampling, and kymograph accumulation.

All geometry operates in native sensor pixel coordinates ``(height, width)`` with
zero Qt, Matplotlib, or OpenCV dependencies.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import ndimage

from frheed.core.image import to_grayscale
from frheed.core.models import (
    EllipseRoi,
    Frame,
    LineProfileResult,
    LineRoi,
    RectRoi,
    RoiStats,
)


class RoiError(ValueError):
    """Raised when an ROI is malformed or yields zero valid pixels in sensor bounds."""


def _validate_image_dims(image: npt.NDArray[Any]) -> tuple[int, int]:
    if image.ndim not in (2, 3):
        raise RoiError(f"Expected 2D or 3D image array, got shape {image.shape}")
    height, width = int(image.shape[0]), int(image.shape[1])
    if height <= 0 or width <= 0:
        raise RoiError(f"Image must have positive dimensions, got shape {image.shape}")
    return height, width


def _validate_finite_coords(*coords: float) -> None:
    if not all(math.isfinite(c) for c in coords):
        raise RoiError(f"ROI coordinates must be finite, got {coords!r}")


def extract_rect_region(
    image: npt.NDArray[Any],
    roi: RectRoi,
) -> npt.NDArray[Any]:
    """Extract an axis-aligned rectangular region in native sensor pixel coordinates.

    Coordinates are clipped cleanly to ``[0, width)`` and ``[0, height)``. Returns a
    contiguous copy so callers cannot mutate the source frame.

    Raises:
        RoiError: If coordinates are non-finite or the clipped region is empty.
    """
    height, width = _validate_image_dims(image)
    xmin, ymin, xmax, ymax = roi.normalized_bounds()
    _validate_finite_coords(xmin, ymin, xmax, ymax)

    x0 = max(0, min(width, math.floor(xmin)))
    y0 = max(0, min(height, math.floor(ymin)))
    x1 = max(0, min(width, math.ceil(xmax)))
    y1 = max(0, min(height, math.ceil(ymax)))

    if x1 <= x0 or y1 <= y0:
        raise RoiError(
            f"Rectangle ROI {roi.roi_id!r} with bounds ({xmin}, {ymin}, {xmax}, {ymax}) "
            f"contains no pixels within image shape ({height}, {width})"
        )

    return np.array(image[y0:y1, x0:x1], copy=True)


def extract_ellipse_region(
    image: npt.NDArray[Any],
    roi: EllipseRoi,
) -> np.ma.MaskedArray[Any, np.dtype[Any]]:
    """Extract an elliptical ROI using an exact analytic mask in native sensor coordinates.

    Pixels whose centers satisfy ``((x - cx) / rx)^2 + ((y - cy) / ry)^2 <= 1`` are
    unmasked (``mask == False``); pixels outside the ellipse are masked (``mask == True``).
    Unclipped ellipse center and semi-axes are preserved when partially outside bounds.

    Raises:
        RoiError: If coordinates are non-finite, semi-axes are non-positive, or zero
            unmasked pixels lie inside the image.
    """
    height, width = _validate_image_dims(image)
    xmin, ymin, xmax, ymax = roi.normalized_bounds()
    _validate_finite_coords(xmin, ymin, xmax, ymax)

    rx = 0.5 * (xmax - xmin)
    ry = 0.5 * (ymax - ymin)
    if rx <= 0.0 or ry <= 0.0:
        raise RoiError(
            f"Ellipse ROI {roi.roi_id!r} must have positive width and height, "
            f"got bounds ({xmin}, {ymin}, {xmax}, {ymax})"
        )

    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)

    x0 = max(0, min(width, math.floor(xmin)))
    y0 = max(0, min(height, math.floor(ymin)))
    x1 = max(0, min(width, math.ceil(xmax)))
    y1 = max(0, min(height, math.ceil(ymax)))

    if x1 <= x0 or y1 <= y0:
        raise RoiError(
            f"Ellipse ROI {roi.roi_id!r} does not intersect image shape ({height}, {width})"
        )

    region = np.array(image[y0:y1, x0:x1], copy=True)
    xs = np.arange(x0, x1, dtype=np.float64) + 0.5
    ys = np.arange(y0, y1, dtype=np.float64) + 0.5
    grid_x, grid_y = np.meshgrid(xs, ys)

    inside = ((grid_x - cx) / rx) ** 2 + ((grid_y - cy) / ry) ** 2 <= 1.0
    if not np.any(inside):
        raise RoiError(f"Ellipse ROI {roi.roi_id!r} contains zero valid pixels inside image bounds")

    mask_2d = ~inside
    if region.ndim == 3:
        mask: npt.NDArray[np.bool_] = np.broadcast_to(
            mask_2d[:, :, np.newaxis], region.shape
        ).copy()
    else:
        mask = mask_2d

    return np.ma.MaskedArray(region, mask=mask)


def extract_line_profile(
    image: Frame | npt.NDArray[Any],
    roi: LineRoi,
    num_samples: int | None = None,
    *,
    timestamp_s: float | None = None,
) -> LineProfileResult:
    """Sample a 1D intensity profile strictly along ``(x1, y1) -> (x2, y2)``.

    Preserves endpoint orientation (including negatively sloped and reversed lines) and
    supports perpendicular strip averaging over ``roi.width_px >= 1.0`` using bilinear
    interpolation (``scipy.ndimage.map_coordinates`` with ``order=1``).
    """
    if isinstance(image, Frame):
        raw_array: npt.NDArray[Any] = image.data
        ts = image.timestamp_s if timestamp_s is None else float(timestamp_s)
    else:
        raw_array = image
        ts = 0.0 if timestamp_s is None else float(timestamp_s)

    height, width = _validate_image_dims(raw_array)
    _validate_finite_coords(roi.x1, roi.y1, roi.x2, roi.y2, roi.width_px)

    if roi.width_px < 1.0:
        raise RoiError(f"LineRoi width_px must be >= 1.0, got {roi.width_px!r}")

    dx = roi.x2 - roi.x1
    dy = roi.y2 - roi.y1
    length = math.hypot(dx, dy)
    if length <= 0.0:
        raise RoiError(f"LineRoi {roi.roi_id!r} must have positive length")

    if num_samples is None:
        n_samples = max(2, round(length) + 1)
    else:
        if num_samples < 2:
            raise ValueError(f"num_samples must be >= 2, got {num_samples!r}")
        n_samples = num_samples

    gray = to_grayscale(raw_array) if raw_array.ndim == 3 else raw_array
    img_f64 = np.asarray(gray, dtype=np.float64)

    positions = np.linspace(0.0, length, n_samples, dtype=np.float64)
    param = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    xs = roi.x1 + param * dx
    ys = roi.y1 + param * dy

    ux = dx / length
    uy = dy / length
    # Unit normal perpendicular to line direction
    px = -uy
    py = ux

    if roi.width_px <= 1.0:
        offsets = np.array([0.0], dtype=np.float64)
    else:
        half_span = 0.5 * (roi.width_px - 1.0)
        n_perp = max(2, math.ceil(roi.width_px))
        offsets = np.linspace(-half_span, half_span, n_perp, dtype=np.float64)

    sample_x = xs[np.newaxis, :] + offsets[:, np.newaxis] * px
    sample_y = ys[np.newaxis, :] + offsets[:, np.newaxis] * py

    eps = 1e-9
    in_bounds = (
        (sample_x >= -eps)
        & (sample_x <= (width - 1) + eps)
        & (sample_y >= -eps)
        & (sample_y <= (height - 1) + eps)
    )
    if not np.any(in_bounds):
        raise RoiError(f"LineRoi {roi.roi_id!r} does not intersect image shape ({height}, {width})")

    clipped_x = np.clip(sample_x, 0.0, float(width - 1))
    clipped_y = np.clip(sample_y, 0.0, float(height - 1))
    sampled = ndimage.map_coordinates(
        img_f64,
        np.array([clipped_y, clipped_x]),
        order=1,
        mode="nearest",
    )

    masked_vals = np.where(in_bounds, sampled, 0.0)
    counts = np.sum(in_bounds, axis=0)
    intensities = np.where(
        counts > 0,
        np.sum(masked_vals, axis=0) / np.maximum(counts, 1),
        0.0,
    ).astype(np.float64)

    return LineProfileResult(
        roi_id=roi.roi_id,
        timestamp_s=ts,
        positions_px=positions,
        intensities=intensities,
        width_px=float(roi.width_px),
    )


def compute_roi_stats(frame: Frame, roi: RectRoi | EllipseRoi) -> RoiStats:
    """Compute monochrome intensity statistics and saturation fraction for a 2D ROI.

    Operates strictly on raw ``frame.data`` in native sensor coordinates.
    """
    if frame.data.ndim != 2:
        raise RoiError(
            f"compute_roi_stats requires 2D monochrome frame data, got shape {frame.data.shape}"
        )

    if isinstance(roi, RectRoi):
        rect_region = extract_rect_region(frame.data, roi)
        values = rect_region.astype(np.float64).ravel()
    elif isinstance(roi, EllipseRoi):
        ellipse_region = extract_ellipse_region(frame.data, roi)
        values = np.asarray(ellipse_region.compressed(), dtype=np.float64)
    else:
        raise TypeError(f"Expected RectRoi or EllipseRoi, got {type(roi).__name__}")

    if values.size == 0:
        raise RoiError(f"ROI {roi.roi_id!r} yielded zero valid pixels")

    ceiling = float(frame.max_possible_value)
    saturated_fraction = float(np.mean(values >= ceiling))

    return RoiStats(
        roi_id=roi.roi_id,
        timestamp_s=float(frame.timestamp_s),
        mean=float(np.mean(values)),
        total=float(np.sum(values)),
        min_value=float(np.min(values)),
        max_value=float(np.max(values)),
        std=float(np.std(values)),
        pixel_count=values.size,
        saturated_fraction=saturated_fraction,
    )


class KymographBuffer:
    """Accumulates 1D ``LineProfileResult`` columns with monotonic timestamps.

    Stores profile history as a 2D ``(profile_length, n_frames)`` array paired with
    a 1D monotonic ``timestamps_s`` array. When the incoming profile length changes,
    the buffer starts a new epoch cleanly and flags the reset instead of printing
    or corrupting accumulated state.
    """

    def __init__(self, max_columns: int | None = None) -> None:
        if max_columns is not None and max_columns < 1:
            raise ValueError(f"max_columns must be >= 1 or None, got {max_columns!r}")
        self._max_columns = max_columns
        self._columns: list[npt.NDArray[np.float64]] = []
        self._timestamps: list[float] = []
        self._positions_px: npt.NDArray[np.float64] | None = None
        self._roi_id: str | None = None
        self._epoch: int = 0
        self._last_append_reset_epoch: bool = False

    def append(self, profile: LineProfileResult) -> bool:
        """Append a line profile column.

        Returns:
            True if a line-length change triggered a new epoch reset, False otherwise.

        Raises:
            ValueError: If profile intensities are empty/non-1D, non-finite timestamp,
                or timestamp is not strictly increasing within the active epoch.
        """
        intensities = np.asarray(profile.intensities, dtype=np.float64)
        positions = np.asarray(profile.positions_px, dtype=np.float64)
        if intensities.ndim != 1 or intensities.size == 0:
            raise ValueError("LineProfileResult.intensities must be a non-empty 1D array")
        if positions.shape != intensities.shape:
            raise ValueError("LineProfileResult.positions_px and intensities must have same shape")
        if not math.isfinite(profile.timestamp_s):
            raise ValueError(f"Timestamp must be finite, got {profile.timestamp_s!r}")

        if not self._columns:
            self._columns = [intensities.copy()]
            self._timestamps = [float(profile.timestamp_s)]
            self._positions_px = positions.copy()
            self._roi_id = profile.roi_id
            self._epoch = 1
            self._last_append_reset_epoch = False
            return False

        if intensities.size != self._columns[0].size:
            self._columns = [intensities.copy()]
            self._timestamps = [float(profile.timestamp_s)]
            self._positions_px = positions.copy()
            self._roi_id = profile.roi_id
            self._epoch += 1
            self._last_append_reset_epoch = True
            return True

        if profile.timestamp_s <= self._timestamps[-1]:
            raise ValueError(
                f"Kymograph timestamps must be strictly increasing "
                f"(got {profile.timestamp_s} <= {self._timestamps[-1]})"
            )

        self._columns.append(intensities.copy())
        self._timestamps.append(float(profile.timestamp_s))
        if self._max_columns is not None and len(self._columns) > self._max_columns:
            excess = len(self._columns) - self._max_columns
            del self._columns[:excess]
            del self._timestamps[:excess]

        self._last_append_reset_epoch = False
        return False

    def clear(self) -> None:
        """Reset the buffer contents."""
        self._columns.clear()
        self._timestamps.clear()
        self._positions_px = None
        self._roi_id = None
        self._last_append_reset_epoch = False

    @property
    def epoch(self) -> int:
        """Current buffer epoch, incremented whenever profile length changes."""
        return self._epoch

    @property
    def last_append_reset_epoch(self) -> bool:
        """Whether the most recent append triggered an epoch reset."""
        return self._last_append_reset_epoch

    @property
    def roi_id(self) -> str | None:
        """Identifier of the ROI currently stored in the buffer."""
        return self._roi_id

    @property
    def num_frames(self) -> int:
        """Number of profile columns accumulated in the active epoch."""
        return len(self._timestamps)

    @property
    def profile_length(self) -> int:
        """Length in samples of each stored profile column."""
        return self._columns[0].size if self._columns else 0

    @property
    def timestamps_s(self) -> npt.NDArray[np.float64]:
        """Monotonic frame timestamps (seconds) for the active epoch."""
        return np.asarray(self._timestamps, dtype=np.float64)

    @property
    def positions_px(self) -> npt.NDArray[np.float64]:
        """1D spatial sample positions along the line ROI in pixels."""
        if self._positions_px is None:
            return np.empty(0, dtype=np.float64)
        return self._positions_px.copy()

    @property
    def image(self) -> npt.NDArray[np.float64]:
        """Return the 2D kymograph array with shape ``(profile_length, num_frames)``."""
        if not self._columns:
            return np.empty((0, 0), dtype=np.float64)
        return np.column_stack(self._columns)
