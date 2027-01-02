"""OpenCV-based USB/webcam camera backend implementing ``CameraSource``."""

import contextlib
import logging
import math
import sys
import threading
import time
import types
from collections.abc import Callable
from typing import Any, Protocol, Self

import cv2
import numpy as np
import numpy.typing as npt

from frheed.cameras import base
from frheed.core import image, models

logger = logging.getLogger(__name__)

# Default upper bound (exclusive) when probing USB indices 0..N-1
DEFAULT_USB_MAX_INDEX: int = 5

# Camera ID prefix used by discover_usb_cameras and OpenCVUsbCamera
_USB_ID_PREFIX: str = "usb:"

# Short backoff between failed USB capture reads (5 ms)
_RETRY_SLEEP_S: float = 0.005

# Max 8-bit pixel value for clipping non-uint8/uint16 frames
_MAX_8BIT: int = 255


class VideoCaptureProtocol(Protocol):
    """Minimal subset of ``cv2.VideoCapture`` required by ``OpenCVUsbCamera``."""

    def isOpened(self) -> bool:  # noqa: N802
        """Return True if the capture device is open."""
        ...

    def read(self) -> tuple[bool, Any]:
        """Grab and decode the next video frame."""
        ...

    def get(self, prop_id: int, /) -> float:
        """Read a numeric OpenCV capture property."""
        ...

    def set(self, prop_id: int, value: float, /) -> bool:
        """Write a numeric OpenCV capture property."""
        ...

    def release(self) -> None:
        """Release the underlying capture device."""
        ...


CaptureFactory = Callable[[int | str, int], VideoCaptureProtocol]


def default_opencv_backend(*, platform: str | None = None) -> int:
    """Return the preferred OpenCV capture backend constant for the given platform.

    Args:
        platform: Optional ``sys.platform`` override (e.g. ``"win32"``, ``"linux"``).

    Returns:
        OpenCV API preference constant (``cv2.CAP_DSHOW`` on Windows, ``cv2.CAP_ANY`` elsewhere).
    """
    plat = sys.platform if platform is None else platform
    if plat == "win32":
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY


def _to_owned_uint8_or_uint16(
    arr: npt.NDArray[Any],
    *,
    already_owned: bool = False,
) -> tuple[npt.NDArray[np.uint8 | np.uint16], int]:
    """Return an owned C-contiguous ``uint8`` or ``uint16`` array and its bit depth."""
    if arr.dtype == np.uint16:
        if already_owned and arr.flags["C_CONTIGUOUS"]:
            return (arr, 16)
        return (np.array(arr, dtype=np.uint16, order="C", copy=True), 16)
    if arr.dtype == np.uint8:
        if already_owned and arr.flags["C_CONTIGUOUS"]:
            return (arr, 8)
        return (np.array(arr, dtype=np.uint8, order="C", copy=True), 8)
    clipped = np.clip(np.rint(arr), 0, _MAX_8BIT).astype(np.uint8, order="C")
    return (clipped, 8)


def _convert_frame_array(
    raw: Any,
    *,
    to_grayscale: bool,
) -> tuple[npt.NDArray[np.uint8 | np.uint16], int, str]:
    """Normalize a raw OpenCV frame to an owned uint8/uint16 array with metadata."""
    arr = np.asarray(raw)
    if arr.ndim not in (2, 3) or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise base.CameraError(f"Unsupported USB frame shape: {arr.shape}")

    if arr.ndim == 2:
        owned, bit_depth = _to_owned_uint8_or_uint16(arr)
        return (owned, bit_depth, "Mono16" if bit_depth == 16 else "Mono8")

    # 3D array (H, W, C)
    channels = arr.shape[2]
    if channels == 1:
        owned, bit_depth = _to_owned_uint8_or_uint16(arr[:, :, 0])
        return (owned, bit_depth, "Mono16" if bit_depth == 16 else "Mono8")

    if to_grayscale:
        if arr.dtype in (np.uint8, np.uint16) and channels in (3, 4):
            code = cv2.COLOR_BGR2GRAY if channels == 3 else cv2.COLOR_BGRA2GRAY
            gray: npt.NDArray[Any] = cv2.cvtColor(arr, code)
            owned, bit_depth = _to_owned_uint8_or_uint16(gray, already_owned=True)
        elif channels in (3, 4):
            gray = image.to_grayscale(arr, bgr=True)
            owned, bit_depth = _to_owned_uint8_or_uint16(gray, already_owned=True)
        elif channels > 1:
            owned, bit_depth = _to_owned_uint8_or_uint16(arr[:, :, 0])
        else:
            raise base.CameraError(f"Unsupported USB frame channel count: {channels}")
        return (owned, bit_depth, "Mono16" if bit_depth == 16 else "Mono8")

    if channels not in (3, 4):
        raise base.CameraError(
            f"Unsupported USB color frame channel count: expected 3 or 4, got {channels}"
        )

    # Preserve native multi-channel color buffer
    owned, bit_depth = _to_owned_uint8_or_uint16(arr)
    prefix = "BGRA" if channels == 4 else "BGR"
    return (owned, bit_depth, f"{prefix}{bit_depth}")


def discover_usb_cameras(
    *,
    max_index: int = DEFAULT_USB_MAX_INDEX,
    backend: int | None = None,
    capture_factory: CaptureFactory | None = None,
) -> list[models.CameraInfo]:
    """Probe USB camera indices ``0 .. max_index - 1`` and return responsive devices.

    Args:
        max_index: Exclusive upper device index to probe.
        backend: Optional OpenCV backend constant; defaults to ``default_opencv_backend()``.
        capture_factory: Optional custom ``VideoCapture`` factory (for testing/DI).

    Returns:
        List of ``CameraInfo`` descriptors for openable USB devices that return a frame.
    """
    effective_backend = default_opencv_backend() if backend is None else backend

    def _cv2_factory(src: int | str, api: int) -> VideoCaptureProtocol:
        cap_obj: VideoCaptureProtocol = cv2.VideoCapture(src, api)
        return cap_obj

    factory: CaptureFactory = _cv2_factory if capture_factory is None else capture_factory

    discovered: list[models.CameraInfo] = []
    for idx in range(max(0, max_index)):
        cap: VideoCaptureProtocol | None = None
        try:
            cap = factory(idx, effective_backend)
            if cap is None or not cap.isOpened():
                continue
            ok, frame = cap.read()
            if not ok or frame is None or getattr(frame, "size", 0) == 0:
                continue
            discovered.append(
                models.CameraInfo(
                    camera_id=f"{_USB_ID_PREFIX}{idx}",
                    backend="usb",
                    name=f"USB Camera {idx}",
                    vendor="OpenCV",
                    model=f"VideoCapture({idx})",
                    serial=str(idx),
                    interface_type="USB",
                    access_status="ReadWrite",
                )
            )
        except (cv2.error, OSError, RuntimeError):
            logger.debug("USB camera probe failed at index %d", idx, exc_info=True)
        finally:
            if cap is not None:
                with contextlib.suppress(cv2.error, OSError, RuntimeError):
                    cap.release()

    return discovered


class OpenCVUsbCamera:
    """OpenCV USB/webcam backend implementing ``CameraSource``.

    Attributes:
        info: Static ``CameraInfo`` metadata for this USB device.
        is_open: Whether the underlying capture device is open.
        is_streaming: Whether frame acquisition is active.
        sensor_shape: Current frame dimensions as ``(height, width)`` in pixels.
        real_fps: Measured sliding-window frame rate in Hz.
        incomplete_frame_count: Cumulative count of failed or empty capture reads.
    """

    def __init__(
        self,
        source: int | str = 0,
        *,
        backend: int | None = None,
        to_grayscale: bool = True,
        capture_factory: CaptureFactory | None = None,
    ) -> None:
        """Initialize an ``OpenCVUsbCamera`` instance.

        Args:
            source: OS camera index (e.g. ``0``), discovery ID (e.g. ``"usb:0"``), or
                video device path/URI.
            backend: Optional OpenCV API preference constant (e.g. ``cv2.CAP_DSHOW``).
            to_grayscale: If True (default), convert BGR/BGRA frames to 2D monochrome.
            capture_factory: Optional custom ``VideoCapture`` factory (for testing/DI).

        Raises:
            TypeError: If ``source`` is a ``bool``.
        """
        if isinstance(source, bool):
            raise TypeError("source must be an int camera index or str path/ID, not bool")
        if isinstance(source, str) and source.startswith(_USB_ID_PREFIX):
            suffix = source.removeprefix(_USB_ID_PREFIX)
            parsed_source: int | str = int(suffix) if suffix.isdigit() else suffix
        else:
            parsed_source = source

        self._source: int | str = parsed_source
        self._backend: int | None = backend
        self._to_grayscale: bool = to_grayscale
        self._capture_factory: CaptureFactory | None = capture_factory
        self._lock = threading.RLock()

        self._cap: VideoCaptureProtocol | None = None
        self._is_open: bool = False
        self._is_streaming: bool = False
        self._sensor_shape: tuple[int, int] = (0, 0)
        self._fps_tracker = base.FpsTracker()
        self._incomplete_frame_count: int = 0
        self._frame_counter: int = 0

        src_label = str(parsed_source)
        self._info = models.CameraInfo(
            camera_id=f"{_USB_ID_PREFIX}{src_label}",
            backend="usb",
            name=f"USB Camera {src_label}",
            vendor="OpenCV",
            model=f"VideoCapture({src_label})",
            serial=src_label,
            interface_type="USB",
            access_status="ReadWrite",
        )

    @property
    def info(self) -> models.CameraInfo:
        """Metadata describing this USB camera."""
        return self._info

    @property
    def is_open(self) -> bool:
        """Whether the underlying capture handle is open."""
        with self._lock:
            return self._is_open and self._cap is not None and self._cap.isOpened()

    @property
    def is_streaming(self) -> bool:
        """Whether frame acquisition is active."""
        with self._lock:
            return self._is_streaming and self.is_open

    @property
    def sensor_shape(self) -> tuple[int, int]:
        """Sensor frame dimensions as ``(height, width)`` in pixels."""
        with self._lock:
            if self.is_open and self._cap is not None:
                height = round(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                width = round(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                if height > 0 and width > 0:
                    self._sensor_shape = (height, width)
            return self._sensor_shape

    @property
    def real_fps(self) -> float:
        """Measured sliding-window frame rate in Hz."""
        return self._fps_tracker.fps

    @property
    def incomplete_frame_count(self) -> int:
        """Cumulative count of failed or incomplete reads."""
        return self._incomplete_frame_count

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def open(self) -> None:
        """Open the requested USB video capture device without probing other indices.

        Raises:
            CameraNotFoundError: If the capture device fails to open.
        """
        with self._lock:
            if self.is_open:
                return
            if self._cap is not None:
                self.close()

            api_backend = default_opencv_backend() if self._backend is None else self._backend
            if self._capture_factory is None:
                cap: VideoCaptureProtocol = cv2.VideoCapture(self._source, api_backend)
            else:
                cap = self._capture_factory(self._source, api_backend)

            if cap is None or not cap.isOpened():
                if cap is not None:
                    with contextlib.suppress(cv2.error, OSError, RuntimeError):
                        cap.release()
                raise base.CameraNotFoundError(
                    f"Failed to open USB camera source {self._source!r} (backend={api_backend})."
                )

            self._cap = cap
            self._is_open = True
            _ = self.sensor_shape

    def start(self) -> None:
        """Begin frame acquisition.

        Raises:
            CameraError: If the camera has not been opened.
        """
        with self._lock:
            if not self.is_open:
                raise base.CameraError("USB camera must be opened before starting acquisition.")
            if self._is_streaming:
                return
            self._fps_tracker.reset()
            self._frame_counter = 0
            self._is_streaming = True

    def stop(self) -> None:
        """Stop frame acquisition (idempotent)."""
        with self._lock:
            self._is_streaming = False
            self._fps_tracker.reset()

    def close(self) -> None:
        """Release the underlying ``VideoCapture`` resource (idempotent)."""
        lock = getattr(self, "_lock", None)
        ctx = lock if lock is not None else contextlib.nullcontext()
        with ctx:
            self.stop()
            cap = getattr(self, "_cap", None)
            if cap is not None:
                try:
                    cap.release()
                except (cv2.error, OSError, RuntimeError):
                    logger.debug("Failed to release USB VideoCapture during close", exc_info=True)
            self._cap = None
            self._is_open = False
            self._sensor_shape = (0, 0)

    def read_frame(
        self,
        timeout_s: float = base.DEFAULT_FRAME_TIMEOUT_S,
        *,
        complete_only: bool = True,
    ) -> models.Frame:
        """Read the next frame iteratively within ``timeout_s``.

        Args:
            timeout_s: Maximum wait duration in seconds (must be finite).
            complete_only: If True, retry on failed reads until a valid frame arrives
                or ``timeout_s`` elapses.

        Returns:
            Owned ``Frame`` in native sensor pixel coordinates.

        Raises:
            ValueError: If ``timeout_s`` is non-finite (``NaN`` or ``inf``).
            CameraError: If the camera is not open or not streaming.
            CameraTimeoutError: If ``timeout_s`` expires without a valid frame.
        """
        if not math.isfinite(timeout_s):
            raise ValueError(f"timeout_s must be finite, got {timeout_s!r}")

        total_timeout_s = max(0.0, timeout_s)
        deadline = time.perf_counter() + total_timeout_s
        attempts = 0
        raw: Any = None

        while True:
            with self._lock:
                if not self.is_open or self._cap is None:
                    raise base.CameraError("USB camera is not open.")
                if not self._is_streaming:
                    raise base.CameraError("USB camera is not streaming; call start() first.")
                ok, raw = self._cap.read()
                attempts += 1
                if ok and raw is not None:
                    break
                self._incomplete_frame_count += 1
                if not complete_only and raw is not None:
                    break

            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise base.CameraTimeoutError(
                    f"Timed out waiting for complete frame from {self._info.camera_id} "
                    f"after {attempts} attempt(s)"
                )
            time.sleep(min(_RETRY_SLEEP_S, remaining))

        timestamp_s = time.perf_counter()
        data, bit_depth, pixel_format = _convert_frame_array(raw, to_grayscale=self._to_grayscale)
        with self._lock:
            self._frame_counter += 1
            frame_id = self._frame_counter
            self._fps_tracker.tick(timestamp_s)
            self._sensor_shape = (data.shape[0], data.shape[1])

        return models.Frame(
            data=data,
            timestamp_s=timestamp_s,
            frame_id=frame_id,
            bit_depth=bit_depth,
            hardware_timestamp_ns=None,
            pixel_format=pixel_format,
            source_id=self._info.camera_id,
        )

    def list_parameters(self) -> list[models.CameraParameter]:
        """List supported camera parameters (populated in follow-up parameter PR).

        Returns:
            Empty list until OpenCV property accessors are added.

        Raises:
            CameraError: If the camera is not open.
        """
        with self._lock:
            if not self.is_open or self._cap is None:
                raise base.CameraError("USB camera must be open to access parameters.")
            return []

    def get_parameter(self, name: str) -> base.CameraParameterValue:
        """Read a named USB camera parameter.

        Args:
            name: Parameter name.

        Raises:
            CameraError: If the camera is not open.
            CameraParameterError: Always raised until property accessors are added.
        """
        with self._lock:
            if not self.is_open or self._cap is None:
                raise base.CameraError("USB camera must be open to access parameters.")
            raise base.CameraParameterError(f"Unknown USB camera parameter '{name}'.")

    def set_parameter(self, name: str, value: base.CameraParameterValue) -> None:
        """Write a named USB camera parameter.

        Args:
            name: Parameter name.
            value: Parameter value.

        Raises:
            CameraError: If the camera is not open.
            CameraParameterError: Always raised until property accessors are added.
        """
        _ = value
        with self._lock:
            if not self.is_open or self._cap is None:
                raise base.CameraError("USB camera must be open to access parameters.")
            raise base.CameraParameterError(f"Unknown USB camera parameter '{name}'.")

    def execute_command(self, name: str) -> None:
        """Raise ``CameraParameterError`` because USB cameras do not expose commands.

        Args:
            name: Command name.

        Raises:
            CameraParameterError: Always raised for USB cameras.
        """
        raise base.CameraParameterError(
            f"USB camera {self._info.camera_id} does not support command '{name}'."
        )
