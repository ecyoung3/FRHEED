"""ROI definitions, region extraction, line-profile sampling, and kymograph accumulation.

All geometry operates in native sensor pixel coordinates ``(height, width)``.
"""

import abc
import collections
import dataclasses
import enum
import hashlib
import logging
import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import ndimage

from frheed.core import image, models

logger = logging.getLogger(__name__)

# Sub-nanopixel tolerance (px) for boundary inclusion checks so IEEE-754 rounding
# (~1e-15 px) does not falsely drop sample points lying exactly on image borders
# x = 0, x = width - 1, y = 0, or y = height - 1.
_BOUNDS_EPSILON_PX: float = 1e-9

# Maximum number of (ROI geometry, frame digest) entries retained in the stats cache.
_ROI_STATS_CACHE_MAXSIZE: int = 256

# BLAKE2b digest length in bytes (128-bit collision resistance, fast on raw frame buffers).
_FRAME_HASH_DIGEST_BYTES: int = 16


class RoiError(ValueError):
    """Raised when an ROI is malformed or yields zero valid pixels in sensor bounds."""


class OverflowPolicy(enum.StrEnum):
    """Behavior when a bounded ``KymographBuffer`` reaches ``max_columns``.

    Attributes:
        RAISE: Raise ``BufferError`` without modifying the buffer.
        WARN_DROP: Emit a ``RuntimeWarning`` and log warning, then drop the oldest column.
    """

    RAISE = "raise"
    WARN_DROP = "warn_drop"


@dataclasses.dataclass(frozen=True, slots=True)
class _CachedPixelStats:
    """Frame-content pixel statistics cached independently of ``roi_id`` and ``timestamp_s``."""

    mean: float
    total: float
    min_value: float
    max_value: float
    std: float
    pixel_count: int
    saturated_fraction: float


@dataclasses.dataclass(frozen=True, slots=True)
class RoiStatsCacheInfo:
    """Diagnostics for the ``RoiBase.stats`` content-hash cache.

    Attributes:
        hits: Number of cached stat lookups returned without recomputation.
        misses: Number of cache misses that triggered pixel extraction and computation.
        currsize: Current number of entries stored in the cache.
        maxsize: Maximum capacity of the LRU cache.
    """

    hits: int
    misses: int
    currsize: int
    maxsize: int


class _RoiStatsCache:
    """Bounded LRU cache mapping ``(roi_geom, frame_digest)`` to ``_CachedPixelStats``."""

    def __init__(self, maxsize: int) -> None:
        self._maxsize = maxsize
        self._entries: collections.OrderedDict[tuple[Any, ...], _CachedPixelStats] = (
            collections.OrderedDict()
        )
        self._hits = 0
        self._misses = 0

    def clear(self) -> None:
        self._entries.clear()
        self._hits = 0
        self._misses = 0

    def info(self) -> RoiStatsCacheInfo:
        return RoiStatsCacheInfo(
            hits=self._hits,
            misses=self._misses,
            currsize=len(self._entries),
            maxsize=self._maxsize,
        )

    def get_or_compute(
        self,
        cache_key: tuple[Any, ...],
        roi_id: str,
        bit_depth: int,
        extract_values: Callable[[], npt.NDArray[np.float64]],
    ) -> _CachedPixelStats:
        cached = self._entries.get(cache_key)
        if cached is not None:
            self._entries.move_to_end(cache_key)
            self._hits += 1
            return cached

        self._misses += 1
        values = extract_values()
        if values.size == 0:
            raise RoiError(f"ROI {roi_id!r} yielded zero valid pixels")
        computed = _summarize_values(values, bit_depth)
        self._entries[cache_key] = computed
        if len(self._entries) > self._maxsize:
            self._entries.popitem(last=False)
        return computed


_ROI_STATS_CACHE = _RoiStatsCache(_ROI_STATS_CACHE_MAXSIZE)


def clear_roi_stats_cache() -> None:
    """Clear all entries and reset hit/miss counters in the ROI stats cache."""
    _ROI_STATS_CACHE.clear()


def get_roi_stats_cache_info() -> RoiStatsCacheInfo:
    """Return current hit, miss, and size statistics for the ROI stats cache.

    Returns:
        ``RoiStatsCacheInfo`` snapshot.
    """
    return _ROI_STATS_CACHE.info()


def _frame_content_digest(frame: models.Frame) -> bytes:
    """Compute a fast 128-bit BLAKE2b digest over raw frame pixel bytes."""
    contig = np.ascontiguousarray(frame.data)
    return hashlib.blake2b(contig, digest_size=_FRAME_HASH_DIGEST_BYTES).digest()


def _summarize_values(values: npt.NDArray[np.float64], bit_depth: int) -> _CachedPixelStats:
    ceiling = (1 << bit_depth) - 1
    return _CachedPixelStats(
        mean=float(np.mean(values)),
        total=float(np.sum(values)),
        min_value=float(np.min(values)),
        max_value=float(np.max(values)),
        std=float(np.std(values)),
        pixel_count=values.size,
        saturated_fraction=float(np.mean(values >= ceiling)),
    )


def _cached_roi_stats(
    roi: "RoiBase",
    frame: models.Frame,
    geom_key: tuple[Any, ...],
    extract_values: Callable[[], npt.NDArray[np.float64]],
) -> models.RoiStats:
    """Look up or compute pixel stats keyed on ROI geometry and frame content digest."""
    if frame.data.ndim != 2:
        raise RoiError(
            f"{type(roi).__name__}.stats requires 2D monochrome frame data, "
            f"got shape {frame.data.shape}"
        )

    cache_key = (
        type(roi).__name__,
        geom_key,
        frame.data.shape,
        frame.data.dtype.str,
        frame.bit_depth,
        _frame_content_digest(frame),
    )
    cached = _ROI_STATS_CACHE.get_or_compute(cache_key, roi.roi_id, frame.bit_depth, extract_values)

    return models.RoiStats(
        roi_id=roi.roi_id,
        timestamp_s=frame.timestamp_s,
        mean=cached.mean,
        total=cached.total,
        min_value=cached.min_value,
        max_value=cached.max_value,
        std=cached.std,
        pixel_count=cached.pixel_count,
        saturated_fraction=cached.saturated_fraction,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class RoiBase(abc.ABC):
    """Abstract base class for immutable ROIs in native sensor pixel coordinates.

    Attributes:
        roi_id: Unique ROI identifier string.
        x1: First endpoint/corner x-coordinate in pixels.
        y1: First endpoint/corner y-coordinate in pixels.
        x2: Second endpoint/corner x-coordinate in pixels.
        y2: Second endpoint/corner y-coordinate in pixels.
        label: Optional human-readable display label.
        color_hex: Optional hex color string for overlay rendering.
    """

    roi_id: str
    x1: float
    y1: float
    x2: float
    y2: float
    label: str = ""
    color_hex: str = "#E69F00"  # Okabe-Ito orange

    def normalized_bounds(self) -> tuple[float, float, float, float]:
        """Return ``(xmin, ymin, xmax, ymax)`` in pixels with ``xmin <= xmax`` and ``ymin <= ymax``.

        Returns:
            Tuple ``(xmin, ymin, xmax, ymax)`` in pixels.
        """
        return (
            min(self.x1, self.x2),
            min(self.y1, self.y2),
            max(self.x1, self.x2),
            max(self.y1, self.y2),
        )

    @abc.abstractmethod
    def _extract_monochrome_values(self, frame: models.Frame) -> npt.NDArray[np.float64]:
        """Extract 1D float64 intensity samples for ``stats`` computation."""

    @abc.abstractmethod
    def stats(self, frame: models.Frame) -> models.RoiStats:
        """Compute monochrome intensity statistics and saturation fraction on ``frame``.

        Results are cached by ROI geometry and frame pixel-content hash so repeated calls
        on identical frames avoid redundant extraction.

        Args:
            frame: 2D monochrome ``Frame`` in native sensor coordinates.

        Returns:
            ``RoiStats`` containing intensity moments, sample count, and saturation fraction.

        Raises:
            RoiError: If the frame is not 2D or the ROI yields zero valid pixels.
        """


@dataclasses.dataclass(frozen=True, slots=True)
class RectRoi(RoiBase):
    """Axis-aligned rectangular ROI in native sensor pixel coordinates.

    Attributes:
        roi_id: Unique ROI identifier string.
        x1: First corner x-coordinate in pixels.
        y1: First corner y-coordinate in pixels.
        x2: Opposite corner x-coordinate in pixels.
        y2: Opposite corner y-coordinate in pixels.
        label: Optional human-readable display label.
        color_hex: Hex color string for overlay rendering (default ``"#E69F00"``, Okabe-Ito orange).
    """

    color_hex: str = "#E69F00"  # Okabe-Ito orange

    def _extract_monochrome_values(self, frame: models.Frame) -> npt.NDArray[np.float64]:
        rect_region = extract_rect_region(frame.data, self)
        return rect_region.astype(np.float64).ravel()

    def stats(self, frame: models.Frame) -> models.RoiStats:
        """Compute intensity statistics inside this rectangular ROI on ``frame``.

        Args:
            frame: 2D monochrome ``Frame`` in native sensor coordinates.

        Returns:
            ``RoiStats`` for pixels inside the clipped rectangle.

        Raises:
            RoiError: If ``frame.data`` is not 2D or the ROI has no pixels in bounds.
        """
        return _cached_roi_stats(
            self, frame, self.normalized_bounds(), lambda: self._extract_monochrome_values(frame)
        )


@dataclasses.dataclass(frozen=True, slots=True)
class EllipseRoi(RoiBase):
    """Axis-aligned elliptical ROI in native sensor pixel coordinates.

    Attributes:
        roi_id: Unique ROI identifier string.
        x1: First bounding-box corner x-coordinate in pixels.
        y1: First bounding-box corner y-coordinate in pixels.
        x2: Opposite bounding-box corner x-coordinate in pixels.
        y2: Opposite bounding-box corner y-coordinate in pixels.
        label: Optional human-readable display label.
        color_hex: Hex color string for overlay rendering
            (default ``"#56B4E9"``, Okabe-Ito sky blue).
    """

    color_hex: str = "#56B4E9"  # Okabe-Ito sky blue

    def _extract_monochrome_values(self, frame: models.Frame) -> npt.NDArray[np.float64]:
        ellipse_region = extract_ellipse_region(frame.data, self)
        return np.asarray(ellipse_region.compressed(), dtype=np.float64)

    def stats(self, frame: models.Frame) -> models.RoiStats:
        """Compute intensity statistics inside this elliptical ROI on ``frame``.

        Args:
            frame: 2D monochrome ``Frame`` in native sensor coordinates.

        Returns:
            ``RoiStats`` for pixels whose centers lie inside the ellipse.

        Raises:
            RoiError: If ``frame.data`` is not 2D or the ellipse yields zero pixels.
        """
        return _cached_roi_stats(
            self, frame, self.normalized_bounds(), lambda: self._extract_monochrome_values(frame)
        )


@dataclasses.dataclass(frozen=True, slots=True)
class LineRoi(RoiBase):
    """Directed line-profile ROI from ``(x1, y1)`` to ``(x2, y2)`` in sensor pixel coordinates.

    Attributes:
        roi_id: Unique ROI identifier string.
        x1: Start endpoint x-coordinate in pixels.
        y1: Start endpoint y-coordinate in pixels.
        x2: End endpoint x-coordinate in pixels.
        y2: End endpoint y-coordinate in pixels.
        label: Optional human-readable display label.
        color_hex: Hex color string for overlay rendering
            (default ``"#009E73"``, Okabe-Ito bluish green).
        width_px: Perpendicular averaging strip width in pixels (``>= 1.0``).
    """

    color_hex: str = "#009E73"  # Okabe-Ito bluish green
    width_px: float = 1.0

    @property
    def length_px(self) -> float:
        """Euclidean length of the line ROI in sensor pixels."""
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)

    def _extract_monochrome_values(self, frame: models.Frame) -> npt.NDArray[np.float64]:
        profile = extract_line_profile(frame, self)
        return profile.intensities

    def stats(self, frame: models.Frame) -> models.RoiStats:
        """Compute intensity statistics along this line profile on ``frame``.

        Args:
            frame: 2D monochrome ``Frame`` in native sensor coordinates.

        Returns:
            ``RoiStats`` summarizing the sampled line-profile intensities.

        Raises:
            RoiError: If ``frame.data`` is not 2D or the line does not intersect the frame.
        """
        geom_key = (self.x1, self.y1, self.x2, self.y2, self.width_px)
        return _cached_roi_stats(
            self, frame, geom_key, lambda: self._extract_monochrome_values(frame)
        )


Roi = RectRoi | EllipseRoi | LineRoi


def _validate_image_dims(img: npt.NDArray[Any]) -> tuple[int, int]:
    if img.ndim not in (2, 3):
        raise RoiError(f"Expected 2D or 3D image array, got shape {img.shape}")
    height, width = int(img.shape[0]), int(img.shape[1])
    if height <= 0 or width <= 0:
        raise RoiError(f"Image must have positive dimensions, got shape {img.shape}")
    return height, width


def _validate_finite_coords(*coords: float) -> None:
    if not all(math.isfinite(c) for c in coords):
        raise RoiError(f"ROI coordinates must be finite, got {coords!r}")


def extract_rect_region(
    img: npt.NDArray[Any],
    roi: RectRoi,
) -> npt.NDArray[Any]:
    """Extract an axis-aligned rectangular region in native sensor pixel coordinates.

    Coordinates are clipped cleanly to ``[0, width)`` and ``[0, height)``. Returns a
    contiguous copy so callers cannot mutate the source frame.

    Args:
        img: 2D or 3D image array of shape ``(height, width[, channels])``.
        roi: Rectangular ROI specifying pixel bounds.

    Returns:
        Contiguous copy of the clipped rectangular sub-array.

    Raises:
        RoiError: If coordinates are non-finite or the clipped region is empty.
    """
    height, width = _validate_image_dims(img)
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

    return np.array(img[y0:y1, x0:x1], copy=True)


def extract_ellipse_region(
    img: npt.NDArray[Any],
    roi: EllipseRoi,
) -> np.ma.MaskedArray[Any, np.dtype[Any]]:
    """Extract an elliptical ROI using an exact analytic mask in native sensor coordinates.

    Pixels whose centers satisfy ``((x - cx) / rx)^2 + ((y - cy) / ry)^2 <= 1`` are
    unmasked (``mask == False``); pixels outside the ellipse are masked (``mask == True``).
    Unclipped ellipse center and semi-axes are preserved when partially outside bounds.

    Args:
        img: 2D or 3D image array of shape ``(height, width[, channels])``.
        roi: Elliptical ROI specifying bounding-box pixel coordinates.

    Returns:
        ``numpy.ma.MaskedArray`` covering the clipped bounding box with pixels outside
        the ellipse masked out.

    Raises:
        RoiError: If coordinates are non-finite, semi-axes are non-positive, or zero
            unmasked pixels lie inside the image.
    """
    height, width = _validate_image_dims(img)
    xmin, ymin, xmax, ymax = roi.normalized_bounds()
    _validate_finite_coords(xmin, ymin, xmax, ymax)

    rx = 0.5 * (xmax - xmin)
    ry = 0.5 * (ymax - ymin)
    if rx <= 0 or ry <= 0:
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

    region = np.array(img[y0:y1, x0:x1], copy=True)
    xs = np.arange(x0, x1, dtype=np.float64) + 0.5
    ys = np.arange(y0, y1, dtype=np.float64) + 0.5
    grid_x, grid_y = np.meshgrid(xs, ys)

    inside = ((grid_x - cx) / rx) ** 2 + ((grid_y - cy) / ry) ** 2 <= 1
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
    img: models.Frame | npt.NDArray[Any],
    roi: LineRoi,
    num_samples: int | None = None,
    *,
    timestamp_s: float | None = None,
) -> models.LineProfileResult:
    """Sample a 1D intensity profile strictly along ``(x1, y1) -> (x2, y2)``.

    Preserves endpoint orientation (including negatively sloped and reversed lines) and
    supports perpendicular strip averaging over ``roi.width_px >= 1.0`` using bilinear
    interpolation (``scipy.ndimage.map_coordinates`` with ``order=1``).

    Args:
        img: Source ``Frame`` or 2D/3D NumPy image array.
        roi: Directed ``LineRoi`` specifying endpoints and strip width in pixels.
        num_samples: Optional explicit number of sample points (``>= 2``); defaults to
            ``max(2, round(length_px) + 1)``.
        timestamp_s: Optional override timestamp in seconds (defaults to
            ``img.timestamp_s`` for a ``Frame`` or ``0.0`` for a raw array).

    Returns:
        ``LineProfileResult`` with positions in pixels and strip-averaged intensities.

    Raises:
        RoiError: If coordinates are non-finite, ``width_px < 1``, length is zero, or
            the line does not intersect the image.
        ValueError: If ``num_samples`` is provided and less than 2.
    """
    if isinstance(img, models.Frame):
        raw_array: npt.NDArray[Any] = img.data
        ts = img.timestamp_s if timestamp_s is None else timestamp_s
    else:
        raw_array = img
        ts = 0.0 if timestamp_s is None else timestamp_s

    height, width = _validate_image_dims(raw_array)
    _validate_finite_coords(roi.x1, roi.y1, roi.x2, roi.y2, roi.width_px)

    if roi.width_px < 1:
        raise RoiError(f"LineRoi width_px must be >= 1.0, got {roi.width_px!r}")

    dx = roi.x2 - roi.x1
    dy = roi.y2 - roi.y1
    length = math.hypot(dx, dy)
    if length <= 0:
        raise RoiError(f"LineRoi {roi.roi_id!r} must have positive length")

    if num_samples is None:
        n_samples = max(2, round(length) + 1)
    else:
        if num_samples < 2:
            raise ValueError(f"num_samples must be >= 2, got {num_samples!r}")
        n_samples = num_samples

    gray = image.to_grayscale(raw_array) if raw_array.ndim == 3 else raw_array
    img_f64 = np.asarray(gray, dtype=np.float64)

    positions = np.linspace(0, length, n_samples, dtype=np.float64)
    param = np.linspace(0, 1, n_samples, dtype=np.float64)
    xs = roi.x1 + param * dx
    ys = roi.y1 + param * dy

    ux = dx / length
    uy = dy / length
    # Unit normal perpendicular to line direction
    px = -uy
    py = ux

    if roi.width_px <= 1:
        offsets = np.array([0.0], dtype=np.float64)
    else:
        half_span = 0.5 * (roi.width_px - 1.0)
        n_perp = max(2, math.ceil(roi.width_px))
        offsets = np.linspace(-half_span, half_span, n_perp, dtype=np.float64)

    sample_x = xs[np.newaxis, :] + offsets[:, np.newaxis] * px
    sample_y = ys[np.newaxis, :] + offsets[:, np.newaxis] * py

    in_bounds = (
        (sample_x >= -_BOUNDS_EPSILON_PX)
        & (sample_x <= (width - 1) + _BOUNDS_EPSILON_PX)
        & (sample_y >= -_BOUNDS_EPSILON_PX)
        & (sample_y <= (height - 1) + _BOUNDS_EPSILON_PX)
    )
    if not np.any(in_bounds):
        raise RoiError(f"LineRoi {roi.roi_id!r} does not intersect image shape ({height}, {width})")

    clipped_x = np.clip(sample_x, 0, width - 1)
    clipped_y = np.clip(sample_y, 0, height - 1)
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

    return models.LineProfileResult(
        roi_id=roi.roi_id,
        timestamp_s=ts,
        positions_px=positions,
        intensities=intensities,
        width_px=roi.width_px,
    )


class KymographBuffer:
    """Accumulates 1D ``LineProfileResult`` columns with monotonic timestamps.

    Stores profile history as a 2D ``(profile_length, num_frames)`` array paired with
    a 1D monotonic ``timestamps_s`` array. When the incoming profile length changes,
    the buffer starts a new epoch cleanly and flags the reset.

    Attributes:
        epoch: Current buffer epoch, incremented whenever profile length changes.
        last_append_reset_epoch: Whether the most recent ``append`` triggered an epoch reset.
        roi_id: Identifier of the ROI currently stored in the buffer, or ``None``.
        num_frames: Number of profile columns accumulated in the active epoch.
        profile_length: Number of spatial samples per stored profile column.
        timestamps_s: 1D array of monotonic frame timestamps in seconds.
        positions_px: 1D array of spatial sample positions in pixels.
        image: 2D kymograph array of shape ``(profile_length, num_frames)``.
    """

    def __init__(
        self,
        max_columns: int | None = None,
        *,
        on_overflow: OverflowPolicy = OverflowPolicy.RAISE,
    ) -> None:
        """Initialize an empty kymograph buffer.

        Args:
            max_columns: Optional maximum number of columns to retain (``>= 1``), or
                ``None`` for unbounded growth.
            on_overflow: Action to take when appending past ``max_columns``:
                ``OverflowPolicy.RAISE`` (default) raises ``BufferError``;
                ``OverflowPolicy.WARN_DROP`` emits a warning and drops the oldest column.

        Raises:
            ValueError: If ``max_columns`` is less than 1 or ``on_overflow`` is invalid.
        """
        if max_columns is not None and max_columns < 1:
            raise ValueError(f"max_columns must be >= 1 or None, got {max_columns!r}")
        self._max_columns = max_columns
        self._on_overflow = OverflowPolicy(on_overflow)
        self._columns: list[npt.NDArray[np.float64]] = []
        self._timestamps: list[float] = []
        self._positions_px: npt.NDArray[np.float64] | None = None
        self._roi_id: str | None = None
        self._epoch: int = 0
        self._last_append_reset_epoch: bool = False

    def append(self, profile: models.LineProfileResult) -> bool:
        """Append a line profile column.

        Args:
            profile: Sampled 1D line profile with finite strictly increasing timestamp.

        Returns:
            True if a line-length change triggered a new epoch reset, False otherwise.

        Raises:
            ValueError: If profile intensities are empty/non-1D, timestamp is non-finite,
                or timestamp is not strictly increasing within the active epoch.
            BufferError: If ``max_columns`` is reached and ``on_overflow`` is
                ``OverflowPolicy.RAISE``.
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
            self._timestamps = [profile.timestamp_s]
            self._positions_px = positions.copy()
            self._roi_id = profile.roi_id
            self._epoch = 1
            self._last_append_reset_epoch = False
            return False

        if intensities.size != self._columns[0].size:
            self._columns = [intensities.copy()]
            self._timestamps = [profile.timestamp_s]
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

        if self._max_columns is not None and len(self._columns) >= self._max_columns:
            if self._on_overflow is OverflowPolicy.RAISE:
                raise BufferError(
                    f"KymographBuffer reached max_columns={self._max_columns}; "
                    f"pass on_overflow=OverflowPolicy.WARN_DROP to allow dropping oldest columns"
                )
            excess = len(self._columns) - self._max_columns + 1
            msg = (
                f"KymographBuffer exceeded max_columns={self._max_columns}; "
                f"discarding {excess} oldest column(s)"
            )
            logger.warning(
                "KymographBuffer exceeded max_columns=%d; discarding %d oldest column(s)",
                self._max_columns,
                excess,
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            del self._columns[:excess]
            del self._timestamps[:excess]

        self._columns.append(intensities.copy())
        self._timestamps.append(profile.timestamp_s)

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
