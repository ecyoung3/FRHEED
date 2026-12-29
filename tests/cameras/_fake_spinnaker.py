"""In-memory stateful fake Spinnaker C library for deterministic headless testing."""

import collections
import ctypes
import dataclasses
from typing import Any

import numpy as np
import numpy.typing as npt

from frheed.cameras import spinnaker_c

FAKE_LIBRARY_VERSION: tuple[int, int, int, int] = (4, 2, 0, 88)


def _unpack_ptr(arg: Any) -> Any:
    """Extract the underlying ctypes object from ``ctypes.byref(...)`` or direct ctype."""
    return getattr(arg, "_obj", arg)


def _write_c_string(text: str, buf: Any, p_buf_len: Any) -> int:
    """Write a NUL-terminated UTF-8 string into a ctypes char buffer following SpinnakerC ABI."""
    len_obj = _unpack_ptr(p_buf_len)
    encoded = text.encode("utf-8")
    needed = len(encoded) + 1
    capacity: int = len_obj.value
    if buf is None or capacity < needed:
        len_obj.value = needed
        return spinnaker_c.SpinError.BUFFER_TOO_SMALL
    raw_bytes = encoded + b"\x00"
    ctypes.memmove(buf, raw_bytes, len(raw_bytes))
    len_obj.value = needed
    return spinnaker_c.SpinError.SUCCESS


@dataclasses.dataclass
class FakeEnumEntry:
    """Single symbolic entry of a fake GenApi enumeration node."""

    symbolic: str
    int_value: int
    available: bool = True
    readable: bool = True


@dataclasses.dataclass
class FakeNode:
    """Fake GenApi nodemap node with typed value, access mode, and range metadata."""

    name: str
    node_type: spinnaker_c.SpinNodeType
    access: spinnaker_c.SpinAccessMode = spinnaker_c.SpinAccessMode.RW
    value: Any = None
    display_name: str = ""
    description: str = ""
    unit: str = ""
    min_value: float | int | None = None
    max_value: float | int | None = None
    inc_value: int = 1
    entries: list[FakeEnumEntry] = dataclasses.field(default_factory=list)
    executed_count: int = 0
    is_done: bool = True

    def __post_init__(self) -> None:
        if not self.display_name:
            self.display_name = self.name


@dataclasses.dataclass
class FakeImage:
    """Fake Spinnaker image buffer that zeroes memory upon release to catch missing copies."""

    data: npt.NDArray[np.uint8 | np.uint16]
    pixel_format_name: str = "Mono8"
    pixel_format_enum: spinnaker_c.SpinPixelFormat = spinnaker_c.SpinPixelFormat.MONO8
    frame_id: int = 1
    timestamp_ns: int = 1_000_000_000
    incomplete: bool = False
    status: spinnaker_c.SpinImageStatus = spinnaker_c.SpinImageStatus.NO_ERROR
    width: int | None = None
    height: int | None = None
    stride: int | None = None
    bits_per_pixel: int | None = None
    raw_bytes: npt.NDArray[np.uint8] | None = None
    null_data_ptr: bool = False
    override_buffer_size: int | None = None
    released: bool = False

    def __post_init__(self) -> None:
        if self.raw_bytes is None:
            self.data = np.ascontiguousarray(self.data)
        if self.height is None:
            self.height = self.data.shape[0]
        if self.width is None:
            self.width = self.data.shape[1]

    @property
    def backing_array(self) -> npt.NDArray[Any]:
        """Return the contiguous buffer exposed via ``spinImageGetData``."""
        return self.raw_bytes if self.raw_bytes is not None else self.data

    @property
    def buffer_size(self) -> int:
        """Return the reported buffer size in bytes."""
        if self.override_buffer_size is not None:
            return self.override_buffer_size
        return self.backing_array.nbytes

    def zero_buffer(self) -> None:
        """Overwrite backing pixel memory to catch missing deep copies."""
        self.backing_array[...] = 0


@dataclasses.dataclass
class FakeCameraDevice:
    """Stateful fake Spinnaker camera with TL device nodes, GenApi nodes, and frame queue."""

    serial: str
    vendor: str = "FLIR"
    model: str = "Blackfly S BFS-PGE-31S4M"
    display_name: str = "FLIR Blackfly S BFS-PGE-31S4M"
    interface_type: str = "GigEVision"
    ip_int: int = (192 << 24) | (168 << 16) | (1 << 8) | 42
    access_status: str = "ReadWrite"
    width: int = 64
    height: int = 48
    tl_nodes: dict[str, FakeNode] = dataclasses.field(default_factory=dict)
    cam_nodes: dict[str, FakeNode] = dataclasses.field(default_factory=dict)
    frames: collections.deque[FakeImage | spinnaker_c.SpinError] = dataclasses.field(
        default_factory=collections.deque
    )
    initialized: bool = False
    streaming: bool = False
    init_count: int = 0
    deinit_count: int = 0
    release_count: int = 0
    begin_acq_count: int = 0
    end_acq_count: int = 0

    def __post_init__(self) -> None:
        if not self.tl_nodes:
            self.tl_nodes = {
                "DeviceSerialNumber": FakeNode(
                    "DeviceSerialNumber",
                    spinnaker_c.SpinNodeType.STRING,
                    spinnaker_c.SpinAccessMode.RO,
                    self.serial,
                ),
                "DeviceVendorName": FakeNode(
                    "DeviceVendorName",
                    spinnaker_c.SpinNodeType.STRING,
                    spinnaker_c.SpinAccessMode.RO,
                    self.vendor,
                ),
                "DeviceModelName": FakeNode(
                    "DeviceModelName",
                    spinnaker_c.SpinNodeType.STRING,
                    spinnaker_c.SpinAccessMode.RO,
                    self.model,
                ),
                "DeviceDisplayName": FakeNode(
                    "DeviceDisplayName",
                    spinnaker_c.SpinNodeType.STRING,
                    spinnaker_c.SpinAccessMode.RO,
                    self.display_name,
                ),
                "DeviceType": FakeNode(
                    "DeviceType",
                    spinnaker_c.SpinNodeType.ENUMERATION,
                    spinnaker_c.SpinAccessMode.RO,
                    self.interface_type,
                    entries=[
                        FakeEnumEntry("GigEVision", 0),
                        FakeEnumEntry("USB3Vision", 1),
                    ],
                ),
                "DeviceAccessStatus": FakeNode(
                    "DeviceAccessStatus",
                    spinnaker_c.SpinNodeType.ENUMERATION,
                    spinnaker_c.SpinAccessMode.RO,
                    self.access_status,
                    entries=[
                        FakeEnumEntry("ReadWrite", 0),
                        FakeEnumEntry("ReadOnly", 1),
                        FakeEnumEntry("Busy", 2),
                    ],
                ),
            }
            if self.ip_int:
                self.tl_nodes["GevDeviceIPAddress"] = FakeNode(
                    "GevDeviceIPAddress",
                    spinnaker_c.SpinNodeType.INTEGER,
                    spinnaker_c.SpinAccessMode.RO,
                    self.ip_int,
                )

        if not self.cam_nodes:
            self.cam_nodes = {
                "Root": FakeNode(
                    "Root",
                    spinnaker_c.SpinNodeType.CATEGORY,
                    spinnaker_c.SpinAccessMode.RO,
                ),
                "NotImplNode": FakeNode(
                    "NotImplNode",
                    spinnaker_c.SpinNodeType.FLOAT,
                    spinnaker_c.SpinAccessMode.NI,
                    0.0,
                ),
                "Width": FakeNode(
                    "Width",
                    spinnaker_c.SpinNodeType.INTEGER,
                    spinnaker_c.SpinAccessMode.RO,
                    self.width,
                    display_name="Frame Width",
                    min_value=16,
                    max_value=2048,
                    inc_value=4,
                ),
                "Height": FakeNode(
                    "Height",
                    spinnaker_c.SpinNodeType.INTEGER,
                    spinnaker_c.SpinAccessMode.RO,
                    self.height,
                    display_name="Frame Height",
                    min_value=16,
                    max_value=1536,
                    inc_value=4,
                ),
                "BinningHorizontal": FakeNode(
                    "BinningHorizontal",
                    spinnaker_c.SpinNodeType.INTEGER,
                    spinnaker_c.SpinAccessMode.RW,
                    1,
                    display_name="Horizontal Binning",
                    min_value=1,
                    max_value=4,
                    inc_value=1,
                ),
                "ExposureTime": FakeNode(
                    "ExposureTime",
                    spinnaker_c.SpinNodeType.FLOAT,
                    spinnaker_c.SpinAccessMode.RW,
                    10000.0,
                    display_name="Exposure Time",
                    description="Exposure integration time in microseconds.",
                    unit="us",
                    min_value=10.0,
                    max_value=1_000_000.0,
                ),
                "Gain": FakeNode(
                    "Gain",
                    spinnaker_c.SpinNodeType.FLOAT,
                    spinnaker_c.SpinAccessMode.RW,
                    0.0,
                    display_name="Gain",
                    description="Analog gain in decibels.",
                    unit="dB",
                    min_value=0.0,
                    max_value=47.0,
                ),
                "AcquisitionFrameRateEnable": FakeNode(
                    "AcquisitionFrameRateEnable",
                    spinnaker_c.SpinNodeType.BOOLEAN,
                    spinnaker_c.SpinAccessMode.RW,
                    True,
                    display_name="Enable Frame Rate",
                ),
                "DeviceUserID": FakeNode(
                    "DeviceUserID",
                    spinnaker_c.SpinNodeType.STRING,
                    spinnaker_c.SpinAccessMode.RW,
                    "RHEED-Main",
                    display_name="Camera Name",
                ),
                "AcquisitionMode": FakeNode(
                    "AcquisitionMode",
                    spinnaker_c.SpinNodeType.ENUMERATION,
                    spinnaker_c.SpinAccessMode.RW,
                    "SingleFrame",
                    display_name="Acquisition Mode",
                    entries=[
                        FakeEnumEntry("Continuous", 0),
                        FakeEnumEntry("SingleFrame", 1),
                        FakeEnumEntry("MultiFrame", 2),
                        FakeEnumEntry("UnavailableMode", 3, available=False),
                    ],
                ),
                "PixelFormat": FakeNode(
                    "PixelFormat",
                    spinnaker_c.SpinNodeType.ENUMERATION,
                    spinnaker_c.SpinAccessMode.RW,
                    "Mono8",
                    display_name="Pixel Format",
                    entries=[
                        FakeEnumEntry("Mono8", 0),
                        FakeEnumEntry("Mono16", 1),
                        FakeEnumEntry("Mono12p", 2),
                    ],
                ),
                "DeviceReset": FakeNode(
                    "DeviceReset",
                    spinnaker_c.SpinNodeType.COMMAND,
                    spinnaker_c.SpinAccessMode.WO,
                    display_name="Reboot",
                    description="Reset the camera device.",
                ),
            }


class FakeSpinnakerCDLL:
    """Fake ``ctypes.CDLL`` implementing Spinnaker C functions with leak tracking."""

    def __init__(self, devices: list[FakeCameraDevice] | None = None) -> None:
        self.devices: list[FakeCameraDevice] = (
            [FakeCameraDevice(serial="24081234")] if devices is None else list(devices)
        )
        self._next_handle: int = 100
        self._last_error: spinnaker_c.SpinError = spinnaker_c.SpinError.SUCCESS
        self._last_error_msg: str = ""

        self.active_systems: set[int] = set()
        self.active_camera_lists: dict[int, list[FakeCameraDevice]] = {}
        self.active_camera_handles: dict[int, FakeCameraDevice] = {}
        self.active_nodemaps: dict[int, dict[str, FakeNode]] = {}
        self.active_nodes: dict[int, FakeNode] = {}
        self.active_enum_entries: dict[int, FakeEnumEntry] = {}
        self.active_images: dict[int, FakeImage] = {}
        self.released_images: list[FakeImage] = []

        self.error_overrides: dict[str, tuple[spinnaker_c.SpinError, str]] = {}
        self.call_log: list[str] = []
        self.timeout_ms_log: list[int] = []

    def _alloc(self) -> int:
        handle = self._next_handle
        self._next_handle += 1
        return handle

    def _fail(self, err: spinnaker_c.SpinError, msg: str = "") -> int:
        self._last_error = err
        self._last_error_msg = msg
        return err

    def _check_override(self, fn_name: str) -> int | None:
        self.call_log.append(fn_name)
        override = self.error_overrides.get(fn_name)
        if override is not None:
            return self._fail(override[0], override[1])
        return None

    # ---- Error reporting ----

    def spinErrorGetLast(self, p_err: Any) -> int:
        _unpack_ptr(p_err).value = self._last_error
        return spinnaker_c.SpinError.SUCCESS

    def spinErrorGetLastMessage(self, buf: Any, p_len: Any) -> int:
        return _write_c_string(self._last_error_msg, buf, p_len)

    # ---- System ----

    def spinSystemGetInstance(self, ph_sys: Any) -> int:
        err = self._check_override("spinSystemGetInstance")
        if err is not None:
            return err
        handle = self._alloc()
        self.active_systems.add(handle)
        _unpack_ptr(ph_sys).value = handle
        return spinnaker_c.SpinError.SUCCESS

    def spinSystemReleaseInstance(self, h_sys: Any) -> int:
        err = self._check_override("spinSystemReleaseInstance")
        if err is not None:
            return err
        handle: int = h_sys.value
        if handle not in self.active_systems:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Unknown system handle")
        if self.active_camera_lists or self.active_camera_handles or self.active_images:
            return self._fail(
                spinnaker_c.SpinError.RESOURCE_IN_USE,
                "Cannot release system while camera lists, cameras, or images are still active",
            )
        self.active_systems.remove(handle)
        return spinnaker_c.SpinError.SUCCESS

    def spinSystemGetLibraryVersion(self, h_sys: Any, p_ver: Any) -> int:
        _ = h_sys
        ver = _unpack_ptr(p_ver)
        ver.major, ver.minor, ver.type, ver.build = FAKE_LIBRARY_VERSION
        return spinnaker_c.SpinError.SUCCESS

    def spinSystemGetCamerasEx(
        self, h_sys: Any, b_upd_iface: Any, b_upd_cams: Any, h_list: Any
    ) -> int:
        _ = (b_upd_iface, b_upd_cams)
        err = self._check_override("spinSystemGetCamerasEx")
        if err is not None:
            return err
        if h_sys.value not in self.active_systems:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid system handle")
        list_handle: int = h_list.value
        if list_handle not in self.active_camera_lists:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera list handle")
        self.active_camera_lists[list_handle] = list(self.devices)
        return spinnaker_c.SpinError.SUCCESS

    # ---- CameraList ----

    def spinCameraListCreateEmpty(self, ph_list: Any) -> int:
        err = self._check_override("spinCameraListCreateEmpty")
        if err is not None:
            return err
        handle = self._alloc()
        self.active_camera_lists[handle] = []
        _unpack_ptr(ph_list).value = handle
        return spinnaker_c.SpinError.SUCCESS

    def spinCameraListClear(self, h_list: Any) -> int:
        self.call_log.append("spinCameraListClear")
        handle: int = h_list.value
        if handle not in self.active_camera_lists:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera list")
        self.active_camera_lists[handle].clear()
        return spinnaker_c.SpinError.SUCCESS

    def spinCameraListDestroy(self, h_list: Any) -> int:
        self.call_log.append("spinCameraListDestroy")
        handle: int = h_list.value
        if handle not in self.active_camera_lists:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera list")
        if self.active_camera_lists[handle]:
            return self._fail(
                spinnaker_c.SpinError.RESOURCE_IN_USE,
                "Camera list must be cleared before destroy",
            )
        del self.active_camera_lists[handle]
        return spinnaker_c.SpinError.SUCCESS

    def spinCameraListGetSize(self, h_list: Any, p_size: Any) -> int:
        handle: int = h_list.value
        if handle not in self.active_camera_lists:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera list")
        _unpack_ptr(p_size).value = len(self.active_camera_lists[handle])
        return spinnaker_c.SpinError.SUCCESS

    def spinCameraListGet(self, h_list: Any, idx: int, ph_cam: Any) -> int:
        handle: int = h_list.value
        cams = self.active_camera_lists.get(handle)
        if cams is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera list")
        if idx < 0 or idx >= len(cams):
            return self._fail(spinnaker_c.SpinError.INVALID_PARAMETER, f"Index {idx} out of range")
        cam_handle = self._alloc()
        self.active_camera_handles[cam_handle] = cams[idx]
        _unpack_ptr(ph_cam).value = cam_handle
        return spinnaker_c.SpinError.SUCCESS

    def spinCameraListGetBySerial(self, h_list: Any, serial_bytes: bytes, ph_cam: Any) -> int:
        handle: int = h_list.value
        cams = self.active_camera_lists.get(handle)
        if cams is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera list")
        serial = serial_bytes.decode("utf-8")
        for dev in cams:
            if dev.serial == serial:
                cam_handle = self._alloc()
                self.active_camera_handles[cam_handle] = dev
                _unpack_ptr(ph_cam).value = cam_handle
                return spinnaker_c.SpinError.SUCCESS
        _unpack_ptr(ph_cam).value = None
        return spinnaker_c.SpinError.SUCCESS

    # ---- Camera ----

    def _get_dev(self, h_cam: Any) -> FakeCameraDevice | None:
        return self.active_camera_handles.get(h_cam.value)

    def spinCameraInit(self, h_cam: Any) -> int:
        err = self._check_override("spinCameraInit")
        if err is not None:
            return err
        dev = self._get_dev(h_cam)
        if dev is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera handle")
        dev.initialized = True
        dev.init_count += 1
        return spinnaker_c.SpinError.SUCCESS

    def _invalidate_nodemaps(self, target_map: dict[str, FakeNode]) -> None:
        stale = [nm_id for nm_id, nm in self.active_nodemaps.items() if nm is target_map]
        for nm_id in stale:
            del self.active_nodemaps[nm_id]

    def spinCameraDeInit(self, h_cam: Any) -> int:
        err = self._check_override("spinCameraDeInit")
        if err is not None:
            return err
        dev = self._get_dev(h_cam)
        if dev is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera handle")
        if dev.streaming:
            return self._fail(
                spinnaker_c.SpinError.RESOURCE_IN_USE, "Cannot deinit while streaming"
            )
        dev.initialized = False
        dev.deinit_count += 1
        self._invalidate_nodemaps(dev.cam_nodes)
        return spinnaker_c.SpinError.SUCCESS

    def spinCameraRelease(self, h_cam: Any) -> int:
        err = self._check_override("spinCameraRelease")
        if err is not None:
            return err
        dev = self._get_dev(h_cam)
        if dev is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera handle")
        if dev.initialized or dev.streaming:
            return self._fail(
                spinnaker_c.SpinError.RESOURCE_IN_USE,
                "Camera must be stopped and deinitialized before release",
            )
        self.active_camera_handles.pop(h_cam.value, None)
        self._invalidate_nodemaps(dev.tl_nodes)
        self._invalidate_nodemaps(dev.cam_nodes)
        dev.release_count += 1
        return spinnaker_c.SpinError.SUCCESS

    def spinCameraIsValid(self, h_cam: Any, pb_valid: Any) -> int:
        _unpack_ptr(pb_valid).value = 1 if self._get_dev(h_cam) is not None else 0
        return spinnaker_c.SpinError.SUCCESS

    def spinCameraIsInitialized(self, h_cam: Any, pb_init: Any) -> int:
        dev = self._get_dev(h_cam)
        if dev is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera handle")
        _unpack_ptr(pb_init).value = 1 if dev.initialized else 0
        return spinnaker_c.SpinError.SUCCESS

    def spinCameraIsStreaming(self, h_cam: Any, pb_stream: Any) -> int:
        dev = self._get_dev(h_cam)
        if dev is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera handle")
        _unpack_ptr(pb_stream).value = 1 if dev.streaming else 0
        return spinnaker_c.SpinError.SUCCESS

    def spinCameraGetNodeMap(self, h_cam: Any, ph_nm: Any) -> int:
        dev = self._get_dev(h_cam)
        if dev is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera handle")
        if not dev.initialized:
            return self._fail(
                spinnaker_c.SpinError.NOT_INITIALIZED, "Camera must be initialized first"
            )
        nm_handle = self._alloc()
        self.active_nodemaps[nm_handle] = dev.cam_nodes
        _unpack_ptr(ph_nm).value = nm_handle
        return spinnaker_c.SpinError.SUCCESS

    def spinCameraGetTLDeviceNodeMap(self, h_cam: Any, ph_nm: Any) -> int:
        dev = self._get_dev(h_cam)
        if dev is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera handle")
        nm_handle = self._alloc()
        self.active_nodemaps[nm_handle] = dev.tl_nodes
        _unpack_ptr(ph_nm).value = nm_handle
        return spinnaker_c.SpinError.SUCCESS

    def spinCameraBeginAcquisition(self, h_cam: Any) -> int:
        err = self._check_override("spinCameraBeginAcquisition")
        if err is not None:
            return err
        dev = self._get_dev(h_cam)
        if dev is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera handle")
        if not dev.initialized:
            return self._fail(spinnaker_c.SpinError.NOT_INITIALIZED, "Camera not initialized")
        if dev.streaming:
            return self._fail(spinnaker_c.SpinError.ERROR, "Camera is already streaming")
        dev.streaming = True
        dev.begin_acq_count += 1
        return spinnaker_c.SpinError.SUCCESS

    def spinCameraEndAcquisition(self, h_cam: Any) -> int:
        err = self._check_override("spinCameraEndAcquisition")
        if err is not None:
            return err
        dev = self._get_dev(h_cam)
        if dev is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera handle")
        if not dev.streaming:
            return self._fail(spinnaker_c.SpinError.ERROR, "Camera is not streaming")
        dev.streaming = False
        dev.end_acq_count += 1
        return spinnaker_c.SpinError.SUCCESS

    def spinCameraGetNextImageEx(self, h_cam: Any, timeout_ms: int, ph_img: Any) -> int:
        self.timeout_ms_log.append(timeout_ms)
        err = self._check_override("spinCameraGetNextImageEx")
        if err is not None:
            return err
        dev = self._get_dev(h_cam)
        if dev is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid camera handle")
        if not dev.streaming:
            return self._fail(spinnaker_c.SpinError.ERROR, "Camera is not streaming")
        if not dev.frames:
            return self._fail(spinnaker_c.SpinError.TIMEOUT, "No frame arrived before timeout")
        item = dev.frames.popleft()
        if isinstance(item, spinnaker_c.SpinError):
            return self._fail(item, f"Injected frame error: {item.name}")
        img_handle = self._alloc()
        self.active_images[img_handle] = item
        _unpack_ptr(ph_img).value = img_handle
        return spinnaker_c.SpinError.SUCCESS

    # ---- Image ----

    def _get_img(self, h_img: Any) -> FakeImage | None:
        return self.active_images.get(h_img.value)

    def spinImageRelease(self, h_img: Any) -> int:
        self.call_log.append("spinImageRelease")
        img = self.active_images.pop(h_img.value, None)
        if img is None:
            return self._fail(
                spinnaker_c.SpinError.INVALID_HANDLE, "Invalid or already released image"
            )
        img.released = True
        img.zero_buffer()
        self.released_images.append(img)
        return spinnaker_c.SpinError.SUCCESS

    def spinImageIsIncomplete(self, h_img: Any, pb_inc: Any) -> int:
        img = self._get_img(h_img)
        if img is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid image handle")
        _unpack_ptr(pb_inc).value = 1 if img.incomplete else 0
        return spinnaker_c.SpinError.SUCCESS

    def spinImageGetStatus(self, h_img: Any, p_status: Any) -> int:
        img = self._get_img(h_img)
        if img is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid image handle")
        _unpack_ptr(p_status).value = img.status
        return spinnaker_c.SpinError.SUCCESS

    def spinImageGetWidth(self, h_img: Any, p_w: Any) -> int:
        img = self._get_img(h_img)
        if img is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid image handle")
        assert img.width is not None
        _unpack_ptr(p_w).value = img.width
        return spinnaker_c.SpinError.SUCCESS

    def spinImageGetHeight(self, h_img: Any, p_h: Any) -> int:
        img = self._get_img(h_img)
        if img is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid image handle")
        assert img.height is not None
        _unpack_ptr(p_h).value = img.height
        return spinnaker_c.SpinError.SUCCESS

    def spinImageGetStride(self, h_img: Any, p_stride: Any) -> int:
        img = self._get_img(h_img)
        if img is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid image handle")
        if img.stride is not None:
            stride = img.stride
        elif img.raw_bytes is not None:
            stride = 0
        else:
            assert img.width is not None
            channels = img.data.shape[2] if img.data.ndim == 3 else 1
            stride = img.width * img.data.itemsize * channels
        _unpack_ptr(p_stride).value = stride
        return spinnaker_c.SpinError.SUCCESS

    def spinImageGetBitsPerPixel(self, h_img: Any, p_bpp: Any) -> int:
        img = self._get_img(h_img)
        if img is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid image handle")
        bpp = img.bits_per_pixel if img.bits_per_pixel is not None else img.data.itemsize * 8
        _unpack_ptr(p_bpp).value = bpp
        return spinnaker_c.SpinError.SUCCESS

    def spinImageGetBufferSize(self, h_img: Any, p_size: Any) -> int:
        img = self._get_img(h_img)
        if img is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid image handle")
        _unpack_ptr(p_size).value = img.buffer_size
        return spinnaker_c.SpinError.SUCCESS

    def spinImageGetData(self, h_img: Any, pp_data: Any) -> int:
        err = self._check_override("spinImageGetData")
        if err is not None:
            return err
        img = self._get_img(h_img)
        if img is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid image handle")
        _unpack_ptr(pp_data).value = None if img.null_data_ptr else img.backing_array.ctypes.data
        return spinnaker_c.SpinError.SUCCESS

    def spinImageGetFrameID(self, h_img: Any, p_id: Any) -> int:
        img = self._get_img(h_img)
        if img is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid image handle")
        _unpack_ptr(p_id).value = img.frame_id
        return spinnaker_c.SpinError.SUCCESS

    def spinImageGetTimeStamp(self, h_img: Any, p_ts: Any) -> int:
        img = self._get_img(h_img)
        if img is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid image handle")
        _unpack_ptr(p_ts).value = img.timestamp_ns
        return spinnaker_c.SpinError.SUCCESS

    def spinImageGetPixelFormat(self, h_img: Any, p_pf: Any) -> int:
        img = self._get_img(h_img)
        if img is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid image handle")
        _unpack_ptr(p_pf).value = img.pixel_format_enum
        return spinnaker_c.SpinError.SUCCESS

    def spinImageGetPixelFormatName(self, h_img: Any, buf: Any, p_len: Any) -> int:
        img = self._get_img(h_img)
        if img is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid image handle")
        return _write_c_string(img.pixel_format_name, buf, p_len)

    # ---- NodeMap & Node ----

    def spinNodeMapGetNode(self, h_nm: Any, name_bytes: bytes, ph_node: Any) -> int:
        nm = self.active_nodemaps.get(h_nm.value)
        if nm is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid nodemap handle")
        node = nm.get(name_bytes.decode("utf-8"))
        if node is None:
            _unpack_ptr(ph_node).value = None
            return spinnaker_c.SpinError.SUCCESS
        node_handle = self._alloc()
        self.active_nodes[node_handle] = node
        _unpack_ptr(ph_node).value = node_handle
        return spinnaker_c.SpinError.SUCCESS

    def spinNodeMapGetNumNodes(self, h_nm: Any, p_count: Any) -> int:
        nm = self.active_nodemaps.get(h_nm.value)
        if nm is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid nodemap handle")
        _unpack_ptr(p_count).value = len(nm)
        return spinnaker_c.SpinError.SUCCESS

    def spinNodeMapGetNodeByIndex(self, h_nm: Any, idx: int, ph_node: Any) -> int:
        nm = self.active_nodemaps.get(h_nm.value)
        if nm is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid nodemap handle")
        nodes = list(nm.values())
        if idx < 0 or idx >= len(nodes):
            return self._fail(spinnaker_c.SpinError.INVALID_INDEX, f"Node index {idx} out of range")
        node_handle = self._alloc()
        self.active_nodes[node_handle] = nodes[idx]
        _unpack_ptr(ph_node).value = node_handle
        return spinnaker_c.SpinError.SUCCESS

    def spinNodeMapReleaseNode(self, h_nm: Any, h_node: Any) -> int:
        if h_nm.value not in self.active_nodemaps:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid nodemap handle")
        if h_node.value not in self.active_nodes:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid or released node")
        del self.active_nodes[h_node.value]
        return spinnaker_c.SpinError.SUCCESS

    def _get_node(self, h_node: Any) -> FakeNode | None:
        return self.active_nodes.get(h_node.value)

    def _get_entry(self, h_entry: Any) -> FakeEnumEntry | None:
        return self.active_enum_entries.get(h_entry.value)

    def spinNodeIsImplemented(self, h_node: Any, pb_res: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        _unpack_ptr(pb_res).value = 0 if node.access == spinnaker_c.SpinAccessMode.NI else 1
        return spinnaker_c.SpinError.SUCCESS

    def spinNodeIsAvailable(self, h_node: Any, pb_res: Any) -> int:
        entry = self._get_entry(h_node)
        if entry is not None:
            _unpack_ptr(pb_res).value = 1 if entry.available else 0
            return spinnaker_c.SpinError.SUCCESS
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        avail = node.access in (
            spinnaker_c.SpinAccessMode.RO,
            spinnaker_c.SpinAccessMode.WO,
            spinnaker_c.SpinAccessMode.RW,
        )
        _unpack_ptr(pb_res).value = 1 if avail else 0
        return spinnaker_c.SpinError.SUCCESS

    def spinNodeIsReadable(self, h_node: Any, pb_res: Any) -> int:
        entry = self._get_entry(h_node)
        if entry is not None:
            _unpack_ptr(pb_res).value = 1 if entry.readable else 0
            return spinnaker_c.SpinError.SUCCESS
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        readable = node.access in (spinnaker_c.SpinAccessMode.RO, spinnaker_c.SpinAccessMode.RW)
        _unpack_ptr(pb_res).value = 1 if readable else 0
        return spinnaker_c.SpinError.SUCCESS

    def spinNodeIsWritable(self, h_node: Any, pb_res: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        writable = node.access in (spinnaker_c.SpinAccessMode.WO, spinnaker_c.SpinAccessMode.RW)
        _unpack_ptr(pb_res).value = 1 if writable else 0
        return spinnaker_c.SpinError.SUCCESS

    def spinNodeGetAccessMode(self, h_node: Any, p_mode: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        _unpack_ptr(p_mode).value = node.access
        return spinnaker_c.SpinError.SUCCESS

    def spinNodeGetType(self, h_node: Any, p_type: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        _unpack_ptr(p_type).value = node.node_type
        return spinnaker_c.SpinError.SUCCESS

    def spinNodeGetName(self, h_node: Any, buf: Any, p_len: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        return _write_c_string(node.name, buf, p_len)

    def spinNodeGetDisplayName(self, h_node: Any, buf: Any, p_len: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        return _write_c_string(node.display_name, buf, p_len)

    def spinNodeGetDescription(self, h_node: Any, buf: Any, p_len: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        return _write_c_string(node.description, buf, p_len)

    def spinNodeToString(self, h_node: Any, buf: Any, p_len: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        return _write_c_string(str(node.value), buf, p_len)

    def spinNodeFromString(self, h_node: Any, val_bytes: bytes) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        node.value = val_bytes.decode("utf-8")
        return spinnaker_c.SpinError.SUCCESS

    # ---- Float ----

    def spinFloatGetValue(self, h_node: Any, p_val: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        _unpack_ptr(p_val).value = float(node.value)
        return spinnaker_c.SpinError.SUCCESS

    def _is_writable_node(self, node: FakeNode) -> bool:
        return node.access in (spinnaker_c.SpinAccessMode.WO, spinnaker_c.SpinAccessMode.RW)

    def spinFloatSetValue(self, h_node: Any, val: float) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        if not self._is_writable_node(node):
            return self._fail(spinnaker_c.SpinError.GENICAM_ACCESS, f"{node.name} not writable")
        if node.min_value is not None and val < node.min_value:
            return self._fail(
                spinnaker_c.SpinError.GENICAM_OUT_OF_RANGE, f"{node.name}={val} below min"
            )
        if node.max_value is not None and val > node.max_value:
            return self._fail(
                spinnaker_c.SpinError.GENICAM_OUT_OF_RANGE, f"{node.name}={val} above max"
            )
        node.value = val
        return spinnaker_c.SpinError.SUCCESS

    def spinFloatGetMin(self, h_node: Any, p_val: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        _unpack_ptr(p_val).value = 0.0 if node.min_value is None else float(node.min_value)
        return spinnaker_c.SpinError.SUCCESS

    def spinFloatGetMax(self, h_node: Any, p_val: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        _unpack_ptr(p_val).value = 0.0 if node.max_value is None else float(node.max_value)
        return spinnaker_c.SpinError.SUCCESS

    def spinFloatGetUnit(self, h_node: Any, buf: Any, p_len: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        return _write_c_string(node.unit, buf, p_len)

    # ---- Integer ----

    def spinIntegerGetValue(self, h_node: Any, p_val: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        _unpack_ptr(p_val).value = int(node.value)
        return spinnaker_c.SpinError.SUCCESS

    def spinIntegerSetValue(self, h_node: Any, val: int) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        if not self._is_writable_node(node):
            return self._fail(spinnaker_c.SpinError.GENICAM_ACCESS, f"{node.name} not writable")
        if node.min_value is not None and val < node.min_value:
            return self._fail(
                spinnaker_c.SpinError.GENICAM_OUT_OF_RANGE, f"{node.name}={val} below min"
            )
        if node.max_value is not None and val > node.max_value:
            return self._fail(
                spinnaker_c.SpinError.GENICAM_OUT_OF_RANGE, f"{node.name}={val} above max"
            )
        node.value = val
        return spinnaker_c.SpinError.SUCCESS

    def spinIntegerGetMin(self, h_node: Any, p_val: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        _unpack_ptr(p_val).value = 0 if node.min_value is None else int(node.min_value)
        return spinnaker_c.SpinError.SUCCESS

    def spinIntegerGetMax(self, h_node: Any, p_val: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        _unpack_ptr(p_val).value = 0 if node.max_value is None else int(node.max_value)
        return spinnaker_c.SpinError.SUCCESS

    def spinIntegerGetInc(self, h_node: Any, p_val: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        _unpack_ptr(p_val).value = node.inc_value
        return spinnaker_c.SpinError.SUCCESS

    # ---- Boolean ----

    def spinBooleanGetValue(self, h_node: Any, pb_val: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        _unpack_ptr(pb_val).value = 1 if node.value else 0
        return spinnaker_c.SpinError.SUCCESS

    def spinBooleanSetValue(self, h_node: Any, val: int) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        node.value = bool(val)
        return spinnaker_c.SpinError.SUCCESS

    # ---- String ----

    def spinStringGetValue(self, h_node: Any, buf: Any, p_len: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        return _write_c_string(str(node.value), buf, p_len)

    def spinStringSetValue(self, h_node: Any, val_bytes: bytes) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid node")
        node.value = val_bytes.decode("utf-8")
        return spinnaker_c.SpinError.SUCCESS

    # ---- Enumeration ----

    def spinEnumerationGetNumEntries(self, h_node: Any, p_count: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid enum node")
        _unpack_ptr(p_count).value = len(node.entries)
        return spinnaker_c.SpinError.SUCCESS

    def spinEnumerationGetEntryByIndex(self, h_node: Any, idx: int, ph_entry: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid enum node")
        if idx < 0 or idx >= len(node.entries):
            return self._fail(spinnaker_c.SpinError.INVALID_INDEX, "Enum entry index out of range")
        eh = self._alloc()
        self.active_enum_entries[eh] = node.entries[idx]
        _unpack_ptr(ph_entry).value = eh
        return spinnaker_c.SpinError.SUCCESS

    def spinEnumerationGetEntryByName(self, h_node: Any, name_bytes: bytes, ph_entry: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid enum node")
        name = name_bytes.decode("utf-8")
        for entry in node.entries:
            if entry.symbolic == name:
                eh = self._alloc()
                self.active_enum_entries[eh] = entry
                _unpack_ptr(ph_entry).value = eh
                return spinnaker_c.SpinError.SUCCESS
        _unpack_ptr(ph_entry).value = None
        return spinnaker_c.SpinError.SUCCESS

    def spinEnumerationGetCurrentEntry(self, h_node: Any, ph_entry: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid enum node")
        for entry in node.entries:
            if entry.symbolic == node.value:
                eh = self._alloc()
                self.active_enum_entries[eh] = entry
                _unpack_ptr(ph_entry).value = eh
                return spinnaker_c.SpinError.SUCCESS
        return self._fail(
            spinnaker_c.SpinError.ERROR, f"Current enum value {node.value!r} not in entries"
        )

    def spinEnumerationReleaseNode(self, h_node: Any, h_entry: Any) -> int:
        if h_node.value not in self.active_nodes:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid enum node")
        if h_entry.value not in self.active_enum_entries:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid or released entry")
        del self.active_enum_entries[h_entry.value]
        return spinnaker_c.SpinError.SUCCESS

    def spinEnumerationSetIntValue(self, h_node: Any, int_val: int) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid enum node")
        for entry in node.entries:
            if entry.int_value == int_val:
                if not entry.available:
                    return self._fail(
                        spinnaker_c.SpinError.NOT_AVAILABLE, f"Entry {entry.symbolic} unavailable"
                    )
                node.value = entry.symbolic
                return spinnaker_c.SpinError.SUCCESS
        return self._fail(spinnaker_c.SpinError.INVALID_VALUE, f"Invalid enum int value {int_val}")

    def spinEnumerationEntryGetIntValue(self, h_entry: Any, p_val: Any) -> int:
        entry = self._get_entry(h_entry)
        if entry is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid enum entry")
        _unpack_ptr(p_val).value = entry.int_value
        return spinnaker_c.SpinError.SUCCESS

    def spinEnumerationEntryGetSymbolic(self, h_entry: Any, buf: Any, p_len: Any) -> int:
        entry = self._get_entry(h_entry)
        if entry is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid enum entry")
        return _write_c_string(entry.symbolic, buf, p_len)

    # ---- Command ----

    def spinCommandExecute(self, h_node: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid command node")
        node.executed_count += 1
        return spinnaker_c.SpinError.SUCCESS

    def spinCommandIsDone(self, h_node: Any, pb_done: Any) -> int:
        node = self._get_node(h_node)
        if node is None:
            return self._fail(spinnaker_c.SpinError.INVALID_HANDLE, "Invalid command node")
        _unpack_ptr(pb_done).value = 1 if node.is_done else 0
        return spinnaker_c.SpinError.SUCCESS
