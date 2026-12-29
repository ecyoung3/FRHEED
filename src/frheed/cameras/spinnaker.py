"""High-level Spinnaker camera backend implementing ``CameraSource``.

Drives Teledyne/FLIR cameras via the ``SpinnakerCLib`` ctypes wrapper.
"""

import contextlib
import ctypes
import ipaddress
import logging
import math
import threading
import time
import types
from collections.abc import Generator
from typing import Self

from frheed.cameras import base, spinnaker_c
from frheed.core import models

logger = logging.getLogger(__name__)

_BACKEND_NAME: str = "spinnaker"
_ID_PREFIX: str = "spinnaker:"
_MS_PER_SECOND: float = 1000.0

# Upper bound on consecutive incomplete GigE/USB3 frames retried within a single read_frame call.
_MAX_INCOMPLETE_RETRIES: int = 16

# Curated user-editable camera settings for UI presentation (matching legacy flir module)
GUI_SETTINGS: dict[str, str] = {
    "AcquisitionFrameRate": "Frame Rate",
    "AcquisitionFrameRateEnable": "Enable Frame Rate",
    "BinningHorizontal": "Horizontal Binning",
    "BinningHorizontalMode": "Horizontal Binning Mode",
    "BinningVertical": "Vertical Binning",
    "BinningVerticalMode": "Vertical Binning Mode",
    "BlackLevel": "Black Level",
    "DeviceIndicatorMode": "LED Behaviour",
    "DeviceUserID": "Camera Name",
    "ExposureAuto": "Auto-Exposure",
    "ExposureMode": "Exposure Mode",
    "ExposureTime": "Exposure Time",
    "GainAuto": "Auto-Gain",
    "Gain": "Gain",
    "Gamma": "Gamma",
    "GammaEnable": "Enable Gamma",
}

# Curated read-only camera info nodes for UI presentation
GUI_INFO: dict[str, str] = {
    "Width": "Frame Width",
    "SensorWidth": "Sensor Width",
    "WidthMax": "Maximum Frame Width",
    "Height": "Frame Height",
    "SensorHeight": "Sensor Height",
    "HeightMax": "Maximum Frame Height",
    "DeviceVendorName": "Vendor",
    "DeviceModelName": "Model",
    "DeviceID": "Serial Number",
    "DeviceTLType": "Type",
    "DeviceTemperature": "Temperature",
    "DeviceUptime": "Uptime",
    "DeviceVersion": "Firmware Version",
    "PixelDynamicRangeMin": "Dynamic Range Minimum",
    "PixelDynamicRangeMax": "Dynamic Range Maximum",
    "PixelFormat": "Pixel Format",
    "PixelSize": "Pixel Size",
    "PowerSupplyCurrent": "Current",
    "PowerSupplyVoltage": "Voltage",
    "SerialPortBaudRate": "Baud Rate",
}

# Curated command nodes for UI presentation
GUI_FUNCTIONS: dict[str, str] = {
    "DeviceReset": "Reboot",
    "FactoryReset": "Factory Reset",
    "SerialReceiveQueueClear": "Clear Serial Port",
}

_NODE_TYPE_LABELS: dict[spinnaker_c.SpinNodeType, base.CameraParameterType] = {
    spinnaker_c.SpinNodeType.FLOAT: base.CameraParameterType.FLOAT,
    spinnaker_c.SpinNodeType.INTEGER: base.CameraParameterType.INT,
    spinnaker_c.SpinNodeType.BOOLEAN: base.CameraParameterType.BOOL,
    spinnaker_c.SpinNodeType.STRING: base.CameraParameterType.STR,
    spinnaker_c.SpinNodeType.ENUMERATION: base.CameraParameterType.ENUM,
    spinnaker_c.SpinNodeType.COMMAND: base.CameraParameterType.COMMAND,
}


def format_ipv4(ip_int: int) -> str:
    """Format a 32-bit big-endian GigE Vision integer IP address as dotted IPv4.

    Args:
        ip_int: 32-bit unsigned integer IPv4 address (network byte order).

    Returns:
        Dotted-quad IPv4 string (e.g. ``"169.254.0.2"``).
    """
    return str(ipaddress.IPv4Address(ip_int & 0xFFFFFFFF))


@contextlib.contextmanager
def _open_node(
    lib: spinnaker_c.SpinnakerCLib,
    h_nm: ctypes.c_void_p,
    name: str,
) -> Generator[ctypes.c_void_p | None]:
    """Acquire a GenApi node by name and release it on context exit."""
    h_node = lib.node_map_get_node(h_nm, name)
    try:
        yield h_node
    finally:
        if h_node is not None:
            lib.node_map_release_node(h_nm, h_node)


def _safe_destroy_camera_list(
    spin: spinnaker_c.SpinnakerCLib,
    h_cam_list: ctypes.c_void_p,
) -> None:
    try:
        spin.camera_list_clear(h_cam_list)
    except base.CameraError:
        logger.debug("Failed to clear Spinnaker camera list", exc_info=True)
    try:
        spin.camera_list_destroy(h_cam_list)
    except base.CameraError:
        logger.debug("Failed to destroy Spinnaker camera list", exc_info=True)


def _read_tl_node_text(
    lib: spinnaker_c.SpinnakerCLib,
    h_tl: ctypes.c_void_p,
    name: str,
) -> str:
    """Safely read a string or enumeration symbolic value from a TL device nodemap."""
    with _open_node(lib, h_tl, name) as h_node:
        if h_node is None:
            return ""
        try:
            if not lib.node_is_available(h_node) or not lib.node_is_readable(h_node):
                return ""
            match lib.node_get_type(h_node):
                case spinnaker_c.SpinNodeType.STRING:
                    return lib.string_get_value(h_node).strip()
                case spinnaker_c.SpinNodeType.ENUMERATION:
                    return lib.enumeration_get_current_symbolic(h_node).strip()
                case _:
                    return lib.node_to_string(h_node).strip()
        except base.CameraError:
            return ""


def _read_tl_ip_address(
    lib: spinnaker_c.SpinnakerCLib,
    h_tl: ctypes.c_void_p,
) -> str | None:
    """Read and format ``GevDeviceIPAddress`` from a TL device nodemap if present."""
    with _open_node(lib, h_tl, "GevDeviceIPAddress") as h_node:
        if h_node is None:
            return None
        try:
            if not lib.node_is_available(h_node) or not lib.node_is_readable(h_node):
                return None
            if lib.node_get_type(h_node) == spinnaker_c.SpinNodeType.INTEGER:
                val = lib.integer_get_value(h_node)
                return None if val == 0 else format_ipv4(val)
            text = lib.node_to_string(h_node).strip()
            if not text or text == "0.0.0.0":
                return None
            try:
                parsed = int(text, 0)
            except ValueError:
                return text
            return None if parsed == 0 else format_ipv4(parsed)
        except base.CameraError:
            return None


def _extract_camera_info(
    lib: spinnaker_c.SpinnakerCLib,
    h_cam: ctypes.c_void_p,
    fallback_index: int,
) -> models.CameraInfo:
    """Extract ``CameraInfo`` from the TL device nodemap without calling ``spinCameraInit``."""
    h_tl = lib.camera_get_tl_device_node_map(h_cam)
    serial = _read_tl_node_text(lib, h_tl, "DeviceSerialNumber")
    if not serial:
        serial = _read_tl_node_text(lib, h_tl, "DeviceID")
    vendor = _read_tl_node_text(lib, h_tl, "DeviceVendorName")
    model = _read_tl_node_text(lib, h_tl, "DeviceModelName")
    display_name = _read_tl_node_text(lib, h_tl, "DeviceDisplayName")
    if not display_name:
        user_id = _read_tl_node_text(lib, h_tl, "DeviceUserID")
        if user_id:
            display_name = user_id
        elif vendor or model:
            display_name = f"{vendor} {model}".strip()
        else:
            display_name = f"Spinnaker Camera {fallback_index}"
    interface_type = _read_tl_node_text(lib, h_tl, "DeviceType")
    access_status = _read_tl_node_text(lib, h_tl, "DeviceAccessStatus")
    ip_address = _read_tl_ip_address(lib, h_tl)

    camera_id = f"{_ID_PREFIX}{serial}" if serial else f"{_ID_PREFIX}{fallback_index}"
    return models.CameraInfo(
        camera_id=camera_id,
        backend=_BACKEND_NAME,
        name=display_name,
        vendor=vendor,
        model=model,
        serial=serial,
        interface_type=interface_type,
        ip_address=ip_address,
        access_status=access_status,
    )


def discover_spinnaker_cameras(
    lib: spinnaker_c.SpinnakerCLib | None = None,
) -> list[models.CameraInfo]:
    """Discover all connected Spinnaker cameras without initializing them.

    Args:
        lib: Optional pre-loaded ``SpinnakerCLib`` instance (for testing/DI).

    Returns:
        List of ``CameraInfo`` entries for all detected Spinnaker cameras.

    Raises:
        CameraError: If the Spinnaker C library cannot be loaded or queried.
    """
    spin = spinnaker_c.SpinnakerCLib() if lib is None else lib
    h_sys: ctypes.c_void_p | None = None
    h_cam_list: ctypes.c_void_p | None = None
    cameras: list[models.CameraInfo] = []

    try:
        h_sys = spin.system_get_instance()
        h_cam_list = spin.camera_list_create_empty()
        spin.system_get_cameras(h_sys, h_cam_list, update_interfaces=True, update_cameras=True)
        count = spin.camera_list_get_size(h_cam_list)
        for idx in range(count):
            h_cam: ctypes.c_void_p | None = None
            try:
                h_cam = spin.camera_list_get(h_cam_list, idx)
                cameras.append(_extract_camera_info(spin, h_cam, idx))
            except base.CameraError:
                logger.debug(
                    "Skipping inaccessible Spinnaker camera at index %d", idx, exc_info=True
                )
            finally:
                if h_cam is not None:
                    try:
                        spin.camera_release(h_cam)
                    except base.CameraError:
                        logger.debug(
                            "Failed to release camera handle during discovery", exc_info=True
                        )
    finally:
        if h_cam_list is not None:
            _safe_destroy_camera_list(spin, h_cam_list)
        if h_sys is not None:
            try:
                spin.system_release_instance(h_sys)
            except base.CameraError:
                logger.debug("Failed to release Spinnaker system during discovery", exc_info=True)

    return cameras


class SpinnakerCamera:
    """Teledyne/FLIR Spinnaker camera backend implementing ``CameraSource``.

    Attributes:
        info: Static ``CameraInfo`` metadata populated on ``open()``.
        is_open: Whether the camera handle is open and initialized.
        is_streaming: Whether continuous acquisition is active.
        sensor_shape: Current sensor ROI dimensions as ``(height, width)`` in pixels.
        real_fps: Measured sliding-window frame rate in Hz.
        incomplete_frame_count: Cumulative count of incomplete frames observed.
    """

    GUI_SETTINGS = GUI_SETTINGS
    GUI_INFO = GUI_INFO
    GUI_FUNCTIONS = GUI_FUNCTIONS

    def __init__(
        self,
        serial_or_index: str | int = 0,
        *,
        lib: spinnaker_c.SpinnakerCLib | None = None,
    ) -> None:
        """Initialize a ``SpinnakerCamera`` handle wrapper.

        Args:
            serial_or_index: Zero-based camera index or serial number string (with or
                without a ``"spinnaker:"`` prefix).
            lib: Optional pre-loaded ``SpinnakerCLib`` instance (for testing/DI).

        Raises:
            TypeError: If ``serial_or_index`` is a ``bool``.
        """
        if isinstance(serial_or_index, bool):
            raise TypeError("serial_or_index must be an int camera index or str serial, not bool")
        self._serial_or_index: str | int = serial_or_index
        self._lib: spinnaker_c.SpinnakerCLib | None = lib
        self._lock = threading.RLock()

        self._h_sys: ctypes.c_void_p | None = None
        self._h_cam: ctypes.c_void_p | None = None
        self._h_nodemap: ctypes.c_void_p | None = None
        self._is_open: bool = False
        self._is_initialized: bool = False
        self._is_streaming: bool = False
        self._sensor_shape: tuple[int, int] = (0, 0)
        self._fps_tracker = base.FpsTracker()
        self._incomplete_frame_count: int = 0

        initial_serial = (
            serial_or_index.removeprefix(_ID_PREFIX) if isinstance(serial_or_index, str) else ""
        )
        self._info = models.CameraInfo(
            camera_id=f"{_ID_PREFIX}{initial_serial or serial_or_index}",
            backend=_BACKEND_NAME,
            name=f"Spinnaker {serial_or_index}",
            serial=initial_serial,
        )

    @property
    def info(self) -> models.CameraInfo:
        """Metadata describing this Spinnaker camera."""
        return self._info

    @property
    def is_open(self) -> bool:
        """Whether the camera handle is open and initialized."""
        return self._is_open

    @property
    def is_streaming(self) -> bool:
        """Whether continuous image acquisition is active."""
        return self._is_streaming

    @property
    def sensor_shape(self) -> tuple[int, int]:
        """Sensor dimensions as ``(height, width)`` in pixels."""
        with self._lock:
            if self._is_open and self._h_nodemap is not None:
                try:
                    height = int(self.get_parameter("Height"))
                    width = int(self.get_parameter("Width"))
                    if height > 0 and width > 0:
                        self._sensor_shape = (height, width)
                except base.CameraError:
                    pass
            return self._sensor_shape

    @property
    def real_fps(self) -> float:
        """Measured sliding-window frame rate in Hz."""
        return self._fps_tracker.fps

    @property
    def incomplete_frame_count(self) -> int:
        """Cumulative count of incomplete frames received."""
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
        """Locate, connect to, and initialize the Spinnaker camera.

        Raises:
            CameraNotFoundError: If no matching Spinnaker camera is detected.
            CameraError: If SDK initialization fails.
        """
        with self._lock:
            if self._is_open:
                return

            if self._lib is None:
                self._lib = spinnaker_c.SpinnakerCLib()
            spin = self._lib

            h_cam_list: ctypes.c_void_p | None = None
            try:
                try:
                    self._h_sys = spin.system_get_instance()
                    h_cam_list = spin.camera_list_create_empty()
                    spin.system_get_cameras(
                        self._h_sys, h_cam_list, update_interfaces=True, update_cameras=True
                    )
                    count = spin.camera_list_get_size(h_cam_list)
                    if count == 0:
                        raise base.CameraNotFoundError("No Spinnaker cameras detected.")

                    if isinstance(self._serial_or_index, int):
                        if self._serial_or_index < 0 or self._serial_or_index >= count:
                            raise base.CameraNotFoundError(
                                f"Spinnaker camera index {self._serial_or_index} out of range "
                                f"(found {count} camera(s))."
                            )
                        h_cam = spin.camera_list_get(h_cam_list, self._serial_or_index)
                        fallback_index = self._serial_or_index
                    else:
                        serial = self._serial_or_index.removeprefix(_ID_PREFIX)
                        found_cam = spin.camera_list_get_by_serial(h_cam_list, serial)
                        if found_cam is None:
                            raise base.CameraNotFoundError(
                                f"Spinnaker camera with serial '{serial}' not found."
                            )
                        h_cam = found_cam
                        fallback_index = 0
                    self._h_cam = h_cam
                finally:
                    if h_cam_list is not None:
                        _safe_destroy_camera_list(spin, h_cam_list)

                self._info = _extract_camera_info(spin, h_cam, fallback_index)
                spin.camera_init(h_cam)
                self._is_initialized = True
                self._h_nodemap = spin.camera_get_node_map(h_cam)
                self._is_open = True
                _ = self.sensor_shape
            except BaseException:
                self.close()
                raise

    def start(self) -> None:
        """Configure continuous acquisition and start streaming frames.

        Raises:
            CameraError: If the camera is not open or acquisition fails to start.
        """
        with self._lock:
            if not self._is_open or self._h_cam is None or self._lib is None:
                raise base.CameraError(
                    "Spinnaker camera must be opened before starting acquisition."
                )
            if self._is_streaming:
                return

            if self._h_nodemap is not None:
                with _open_node(self._lib, self._h_nodemap, "AcquisitionMode") as h_acq_mode:
                    if h_acq_mode is not None:
                        try:
                            if self._lib.node_is_writable(h_acq_mode):
                                self._lib.enumeration_set_by_name(h_acq_mode, "Continuous")
                        except base.CameraError:
                            logger.debug(
                                "Could not set AcquisitionMode='Continuous'; proceeding",
                                exc_info=True,
                            )

            already_streaming = False
            try:
                already_streaming = self._lib.camera_is_streaming(self._h_cam)
            except base.CameraError:
                already_streaming = False

            if not already_streaming:
                self._lib.camera_begin_acquisition(self._h_cam)

            self._fps_tracker.reset()
            self._is_streaming = True

    def stop(self) -> None:
        """Stop image acquisition (idempotent)."""
        with self._lock:
            if self._lib is not None and self._h_cam is not None:
                should_end = self._is_streaming
                if not should_end and self._is_initialized:
                    try:
                        should_end = self._lib.camera_is_streaming(self._h_cam)
                    except base.CameraError:
                        should_end = False
                if should_end:
                    try:
                        self._lib.camera_end_acquisition(self._h_cam)
                    except base.CameraError:
                        logger.warning("spinCameraEndAcquisition failed during stop", exc_info=True)
            self._is_streaming = False
            self._fps_tracker.reset()

    def close(self) -> None:
        """Safely tear down acquisition, camera, and system handles (idempotent)."""
        lock = getattr(self, "_lock", None)
        ctx = lock if lock is not None else contextlib.nullcontext()
        with ctx:
            spin = getattr(self, "_lib", None)
            self.stop()

            h_cam = getattr(self, "_h_cam", None)
            if spin is not None and h_cam is not None:
                if getattr(self, "_is_initialized", False):
                    try:
                        spin.camera_deinit(h_cam)
                    except base.CameraError:
                        logger.warning("spinCameraDeInit failed during close", exc_info=True)
                try:
                    spin.camera_release(h_cam)
                except base.CameraError:
                    logger.warning("spinCameraRelease failed during close", exc_info=True)

            h_sys = getattr(self, "_h_sys", None)
            if spin is not None and h_sys is not None:
                try:
                    spin.system_release_instance(h_sys)
                except base.CameraError:
                    logger.warning("spinSystemReleaseInstance failed during close", exc_info=True)

            self._h_nodemap = None
            self._h_cam = None
            self._h_sys = None
            self._is_initialized = False
            self._is_open = False
            self._is_streaming = False
            self._sensor_shape = (0, 0)

    def read_frame(
        self,
        timeout_s: float = base.DEFAULT_FRAME_TIMEOUT_S,
        *,
        complete_only: bool = True,
    ) -> models.Frame:
        """Acquire the next frame, copying pixel bytes before releasing the SDK buffer.

        Args:
            timeout_s: Maximum wait duration in seconds (must be finite).
            complete_only: If True (default), retry on incomplete frames until a complete
                frame arrives or retries/timeout expire.

        Returns:
            Owned ``Frame`` with host timestamp, hardware timestamp, and pixel buffer.

        Raises:
            ValueError: If ``timeout_s`` is non-finite (``NaN`` or ``inf``).
            CameraError: If the camera is not open or not streaming.
            CameraTimeoutError: If no complete frame arrives within ``timeout_s`` or
                ``_MAX_INCOMPLETE_RETRIES`` consecutive incomplete frames occur.
        """
        if not math.isfinite(timeout_s):
            raise ValueError(f"timeout_s must be finite, got {timeout_s!r}")

        with self._lock:
            if not self._is_open or self._h_cam is None or self._lib is None:
                raise base.CameraError("Spinnaker camera is not open.")
            if not self._is_streaming:
                raise base.CameraError("Spinnaker camera is not streaming; call start() first.")

            spin = self._lib
            h_cam = self._h_cam
            total_timeout_s = max(0.0, timeout_s)
            deadline = time.perf_counter() + total_timeout_s
            incomplete_attempts = 0

            for attempt in range(_MAX_INCOMPLETE_RETRIES):
                if attempt == 0:
                    remaining_ms = (
                        max(1, round(total_timeout_s * _MS_PER_SECOND))
                        if total_timeout_s > 0
                        else 0
                    )
                else:
                    remaining_s = deadline - time.perf_counter()
                    if remaining_s <= 0:
                        break
                    remaining_ms = max(1, round(remaining_s * _MS_PER_SECOND))

                h_img = spin.camera_get_next_image_ex(h_cam, remaining_ms)
                try:
                    if spin.image_is_incomplete(h_img):
                        self._incomplete_frame_count += 1
                        incomplete_attempts += 1
                        if complete_only:
                            if (
                                attempt + 1 >= _MAX_INCOMPLETE_RETRIES
                                or time.perf_counter() >= deadline
                            ):
                                break
                            continue

                    timestamp_s = time.perf_counter()
                    frame_id = spin.image_get_frame_id(h_img)
                    hw_timestamp_ns = spin.image_get_timestamp(h_img)
                    data, bit_depth, pixel_format = spin.image_to_array(h_img)
                finally:
                    spin.image_release(h_img)

                self._fps_tracker.tick(timestamp_s)
                self._sensor_shape = (data.shape[0], data.shape[1])
                return models.Frame(
                    data=data,
                    timestamp_s=timestamp_s,
                    frame_id=frame_id,
                    bit_depth=bit_depth,
                    hardware_timestamp_ns=hw_timestamp_ns,
                    pixel_format=pixel_format,
                    source_id=self._info.camera_id,
                )

            raise base.CameraTimeoutError(
                f"Received {incomplete_attempts} consecutive incomplete frame(s) "
                f"from {self._info.camera_id} within {total_timeout_s:.3f}s"
            )

    def _require_nodemap(self) -> tuple[spinnaker_c.SpinnakerCLib, ctypes.c_void_p]:
        if not self._is_open or self._lib is None or self._h_nodemap is None:
            raise base.CameraError("Spinnaker camera must be open to access parameters.")
        return (self._lib, self._h_nodemap)

    def _build_parameter(
        self,
        spin: spinnaker_c.SpinnakerCLib,
        h_node: ctypes.c_void_p,
    ) -> models.CameraParameter | None:
        node_type = spin.node_get_type(h_node)
        value_type = _NODE_TYPE_LABELS.get(node_type)
        if value_type is None:
            return None

        spin_access = spin.node_get_access_mode(h_node)
        if spin_access == spinnaker_c.SpinAccessMode.NI:
            return None

        access = spinnaker_c.to_camera_access_mode(spin_access)
        name = spin.node_get_name(h_node)
        if not name:
            return None

        try:
            display_name = spin.node_get_display_name(h_node)
        except base.CameraError:
            display_name = name
        try:
            description = spin.node_get_description(h_node)
        except base.CameraError:
            description = ""

        value: base.CameraParameterValue | None = None
        unit = ""
        min_value: float | int | None = None
        max_value: float | int | None = None
        choices: tuple[str, ...] = ()

        if access.readable:
            match node_type:
                case spinnaker_c.SpinNodeType.FLOAT:
                    with contextlib.suppress(base.CameraError):
                        value = spin.float_get_value(h_node)
                    with contextlib.suppress(base.CameraError):
                        min_value = spin.float_get_min(h_node)
                    with contextlib.suppress(base.CameraError):
                        max_value = spin.float_get_max(h_node)
                    with contextlib.suppress(base.CameraError):
                        unit = spin.float_get_unit(h_node)
                case spinnaker_c.SpinNodeType.INTEGER:
                    with contextlib.suppress(base.CameraError):
                        value = spin.integer_get_value(h_node)
                    with contextlib.suppress(base.CameraError):
                        min_value = spin.integer_get_min(h_node)
                    with contextlib.suppress(base.CameraError):
                        max_value = spin.integer_get_max(h_node)
                case spinnaker_c.SpinNodeType.BOOLEAN:
                    with contextlib.suppress(base.CameraError):
                        value = spin.boolean_get_value(h_node)
                case spinnaker_c.SpinNodeType.STRING:
                    with contextlib.suppress(base.CameraError):
                        value = spin.string_get_value(h_node)
                case spinnaker_c.SpinNodeType.ENUMERATION:
                    with contextlib.suppress(base.CameraError):
                        value = spin.enumeration_get_current_symbolic(h_node)
                    with contextlib.suppress(base.CameraError):
                        choices = spin.enumeration_get_choices(h_node)
                case _:
                    pass
        elif (
            node_type == spinnaker_c.SpinNodeType.ENUMERATION
            and access is not models.CameraAccessMode.NOT_AVAILABLE
        ):
            with contextlib.suppress(base.CameraError):
                choices = spin.enumeration_get_choices(h_node)

        return models.CameraParameter(
            name=name,
            value_type=value_type,
            access=access,
            value=value,
            display_name=display_name,
            description=description,
            unit=unit,
            min_value=min_value,
            max_value=max_value,
            choices=choices,
        )

    def list_parameters(self) -> list[models.CameraParameter]:
        """List all implemented GenICam parameter and command nodes.

        Returns:
            List of ``CameraParameter`` descriptors.

        Raises:
            CameraError: If the camera is not open.
        """
        with self._lock:
            spin, h_nm = self._require_nodemap()
            num_nodes = spin.node_map_get_num_nodes(h_nm)
            params: list[models.CameraParameter] = []

            for idx in range(num_nodes):
                try:
                    h_node = spin.node_map_get_node_by_index(h_nm, idx)
                except base.CameraError:
                    logger.debug(
                        "Skipping inaccessible nodemap node at index %d", idx, exc_info=True
                    )
                    continue
                if h_node is None:
                    continue
                try:
                    param = self._build_parameter(spin, h_node)
                    if param is not None:
                        params.append(param)
                except base.CameraError:
                    logger.debug("Failed to inspect nodemap node at index %d", idx, exc_info=True)
                finally:
                    with contextlib.suppress(base.CameraError):
                        spin.node_map_release_node(h_nm, h_node)

            return params

    def get_parameter(self, name: str) -> base.CameraParameterValue:
        """Read the typed current value of a GenICam parameter.

        Args:
            name: GenICam node name (e.g. ``"ExposureTime"``, ``"PixelFormat"``).

        Returns:
            Typed parameter value.

        Raises:
            CameraError: If the camera is not open.
            CameraParameterError: If ``name`` is absent, unreadable, or a command node.
        """
        with self._lock:
            spin, h_nm = self._require_nodemap()
            with _open_node(spin, h_nm, name) as h_node:
                if h_node is None:
                    raise base.CameraParameterError(
                        f"Parameter '{name}' not found on {self._info.camera_id}"
                    )
                node_type = spin.node_get_type(h_node)
                if node_type == spinnaker_c.SpinNodeType.COMMAND:
                    raise base.CameraParameterError(
                        f"'{name}' is a command node; call execute_command('{name}') instead."
                    )
                if not spin.node_is_readable(h_node):
                    raise base.CameraParameterError(
                        f"Parameter '{name}' is not readable on {self._info.camera_id}"
                    )
                match node_type:
                    case spinnaker_c.SpinNodeType.FLOAT:
                        return spin.float_get_value(h_node)
                    case spinnaker_c.SpinNodeType.INTEGER:
                        return spin.integer_get_value(h_node)
                    case spinnaker_c.SpinNodeType.BOOLEAN:
                        return spin.boolean_get_value(h_node)
                    case spinnaker_c.SpinNodeType.STRING:
                        return spin.string_get_value(h_node)
                    case spinnaker_c.SpinNodeType.ENUMERATION:
                        return spin.enumeration_get_current_symbolic(h_node)
                    case _:
                        return spin.node_to_string(h_node)

    def set_parameter(self, name: str, value: base.CameraParameterValue) -> None:
        """Write a typed value to a writable GenICam parameter.

        Args:
            name: GenICam node name.
            value: New parameter value matching the node's GenICam type.

        Raises:
            CameraError: If the camera is not open.
            CameraParameterError: If ``name`` is absent, read-only, a command node, or
                ``value`` has an incompatible type.
        """
        with self._lock:
            spin, h_nm = self._require_nodemap()
            with _open_node(spin, h_nm, name) as h_node:
                if h_node is None:
                    raise base.CameraParameterError(
                        f"Parameter '{name}' not found on {self._info.camera_id}"
                    )
                node_type = spin.node_get_type(h_node)
                if node_type == spinnaker_c.SpinNodeType.COMMAND:
                    raise base.CameraParameterError(
                        f"'{name}' is a command node; call execute_command('{name}') instead."
                    )
                if not spin.node_is_writable(h_node):
                    raise base.CameraParameterError(
                        f"Parameter '{name}' is not writable on {self._info.camera_id}"
                    )
                match node_type:
                    case spinnaker_c.SpinNodeType.FLOAT:
                        if isinstance(value, bool) or not isinstance(value, int | float):
                            raise base.CameraParameterError(
                                f"Float parameter '{name}' requires float/int, "
                                f"got {type(value).__name__}"
                            )
                        spin.float_set_value(h_node, float(value))
                    case spinnaker_c.SpinNodeType.INTEGER:
                        if isinstance(value, bool) or not isinstance(value, int):
                            raise base.CameraParameterError(
                                f"Integer parameter '{name}' requires int, "
                                f"got {type(value).__name__}"
                            )
                        spin.integer_set_value(h_node, value)
                    case spinnaker_c.SpinNodeType.BOOLEAN:
                        if not isinstance(value, bool):
                            raise base.CameraParameterError(
                                f"Boolean parameter '{name}' requires bool, "
                                f"got {type(value).__name__}"
                            )
                        spin.boolean_set_value(h_node, value=value)
                    case spinnaker_c.SpinNodeType.STRING:
                        if not isinstance(value, str):
                            raise base.CameraParameterError(
                                f"String parameter '{name}' requires str, "
                                f"got {type(value).__name__}"
                            )
                        spin.string_set_value(h_node, value)
                    case spinnaker_c.SpinNodeType.ENUMERATION:
                        if isinstance(value, str):
                            spin.enumeration_set_by_name(h_node, value)
                        elif isinstance(value, int) and not isinstance(value, bool):
                            spin.enumeration_set_int_value(h_node, value)
                        else:
                            raise base.CameraParameterError(
                                f"Enumeration parameter '{name}' requires str symbolic name or int"
                            )
                    case _:
                        spin.node_from_string(h_node, str(value))

    def execute_command(self, name: str) -> None:
        """Execute a GenICam command node (e.g. ``DeviceReset``).

        Args:
            name: GenICam command node name.

        Raises:
            CameraError: If the camera is not open.
            CameraParameterError: If ``name`` is absent, not a command node, or not executable.
        """
        with self._lock:
            spin, h_nm = self._require_nodemap()
            with _open_node(spin, h_nm, name) as h_node:
                if h_node is None:
                    raise base.CameraParameterError(
                        f"Command '{name}' not found on {self._info.camera_id}"
                    )
                node_type = spin.node_get_type(h_node)
                if node_type != spinnaker_c.SpinNodeType.COMMAND:
                    raise base.CameraParameterError(
                        f"Node '{name}' is not a command node (type={node_type.name})."
                    )
                if not spin.node_is_writable(h_node):
                    raise base.CameraParameterError(
                        f"Command '{name}' is not currently executable on {self._info.camera_id}"
                    )
                spin.command_execute(h_node)
