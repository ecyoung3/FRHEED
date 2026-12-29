"""Backend-agnostic camera protocol, exceptions, parameter types, and FPS tracking."""

import collections
import enum
import math
import time
import types
from typing import Protocol, Self, runtime_checkable

from frheed.core import models

# Default timeout in seconds when waiting for the next camera frame.
DEFAULT_FRAME_TIMEOUT_S: float = 2.0

# Default sliding-window size (frames) for real-time FPS estimation (~2 s at 30 fps).
DEFAULT_FPS_WINDOW_SIZE: int = 60

# At least 2 timestamps are required to compute a non-zero inter-frame interval.
_MIN_FPS_WINDOW_SIZE: int = 2

type CameraParameterValue = float | int | bool | str


class CameraParameterType(enum.StrEnum):
    """Canonical data types for camera configuration parameters.

    Attributes:
        FLOAT: Floating-point scalar parameter.
        INT: Integer scalar parameter.
        BOOL: Boolean toggle parameter.
        STR: String text parameter.
        ENUM: Discrete symbolic enumeration parameter.
        COMMAND: Executable write-only camera command node.
    """

    FLOAT = "float"
    INT = "int"
    BOOL = "bool"
    STR = "str"
    ENUM = "enum"
    COMMAND = "command"


class CameraError(Exception):
    """Base exception raised for camera lifecycle, acquisition, or SDK failures."""


class CameraTimeoutError(CameraError):
    """Raised when waiting for a camera frame exceeds the requested timeout."""


class CameraNotFoundError(CameraError):
    """Raised when a requested camera device cannot be located."""


class CameraParameterError(CameraError):
    """Raised when reading, writing, or executing a camera parameter fails."""


class FpsTracker:
    """Sliding-window frames-per-second estimator using monotonic timestamps.

    Attributes:
        sample_count: Number of frame timestamps currently stored in the window.
        fps: Measured acquisition frame rate in Hz over the stored window.
    """

    def __init__(self, window_size: int = DEFAULT_FPS_WINDOW_SIZE) -> None:
        """Initialize the FPS tracker.

        Args:
            window_size: Maximum number of frame timestamps retained (``>= 2``).

        Raises:
            ValueError: If ``window_size < 2``.
        """
        if window_size < _MIN_FPS_WINDOW_SIZE:
            raise ValueError(f"window_size must be at least {_MIN_FPS_WINDOW_SIZE}")
        self._timestamps: collections.deque[float] = collections.deque(maxlen=window_size)

    def tick(self, timestamp_s: float | None = None) -> float:
        """Record a frame timestamp and return the recorded monotonic time.

        Args:
            timestamp_s: Optional explicit timestamp in seconds; defaults to
                ``time.perf_counter()``.

        Returns:
            Recorded timestamp in seconds.
        """
        ts = time.perf_counter() if timestamp_s is None else timestamp_s
        if not math.isfinite(ts):
            raise ValueError(f"timestamp_s must be finite, got {ts!r}")
        self._timestamps.append(ts)
        return ts

    def reset(self) -> None:
        """Clear all recorded frame timestamps."""
        self._timestamps.clear()

    @property
    def sample_count(self) -> int:
        """Number of timestamps currently in the sliding window."""
        return len(self._timestamps)

    @property
    def fps(self) -> float:
        """Measured frame rate in Hz over the sliding window."""
        timestamps = tuple(self._timestamps)
        n = len(timestamps)
        if n < _MIN_FPS_WINDOW_SIZE:
            return 0.0
        dt = timestamps[-1] - timestamps[0]
        if not math.isfinite(dt) or dt <= 0:
            return 0.0
        return (n - 1) / dt


@runtime_checkable
class CameraSource(Protocol):
    """Unified protocol implemented by all FRHEED camera backends."""

    @property
    def info(self) -> models.CameraInfo:
        """Immutable metadata describing this camera device."""
        ...

    @property
    def is_open(self) -> bool:
        """Whether the camera device is currently open."""
        ...

    @property
    def is_streaming(self) -> bool:
        """Whether continuous acquisition is active."""
        ...

    @property
    def sensor_shape(self) -> tuple[int, int]:
        """Sensor frame dimensions as ``(height, width)`` in pixels."""
        ...

    @property
    def real_fps(self) -> float:
        """Measured sliding-window frame rate in Hz."""
        ...

    @property
    def incomplete_frame_count(self) -> int:
        """Cumulative count of incomplete frames observed."""
        ...

    def __enter__(self) -> Self: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None: ...

    def open(self) -> None:
        """Connect to and initialize the camera device."""
        ...

    def close(self) -> None:
        """Stop acquisition and release camera resources."""
        ...

    def start(self) -> None:
        """Begin continuous frame acquisition."""
        ...

    def stop(self) -> None:
        """Stop frame acquisition."""
        ...

    def read_frame(
        self,
        timeout_s: float = DEFAULT_FRAME_TIMEOUT_S,
        *,
        complete_only: bool = True,
    ) -> models.Frame:
        """Acquire and return the next camera frame.

        Args:
            timeout_s: Maximum time to wait for a frame in seconds.
            complete_only: If True, retry until a complete frame arrives within ``timeout_s``.

        Returns:
            Owned ``Frame`` in native sensor pixel coordinates.

        Raises:
            CameraError: If the camera is not open or not streaming.
            CameraTimeoutError: If no acceptable frame arrives within ``timeout_s``.
        """
        ...

    def list_parameters(self) -> list[models.CameraParameter]:
        """Return descriptors for all supported camera parameters."""
        ...

    def get_parameter(self, name: str) -> CameraParameterValue:
        """Read the current value of a named camera parameter.

        Args:
            name: Parameter identifier string.

        Returns:
            Current parameter value.

        Raises:
            CameraError: If the camera is not open.
            CameraParameterError: If ``name`` is unknown or unreadable.
        """
        ...

    def set_parameter(self, name: str, value: CameraParameterValue) -> None:
        """Write a new value to a named camera parameter.

        Args:
            name: Parameter identifier string.
            value: New parameter value matching the parameter's expected type.

        Raises:
            CameraError: If the camera is not open.
            CameraParameterError: If ``name`` is unknown, read-only, or ``value`` is invalid.
        """
        ...

    def execute_command(self, name: str) -> None:
        """Execute a named camera command node.

        Args:
            name: Command identifier string.

        Raises:
            CameraError: If the camera is not open.
            CameraParameterError: If ``name`` is unknown or not executable.
        """
        ...
