"""Pure-Python ctypes bindings for the Teledyne/FLIR Spinnaker C API.

Function signatures and enum values match Spinnaker C SDK headers:
``SpinnakerC.h``, ``SpinnakerGenApiC.h``, ``SpinnakerDefsC.h``,
``SpinnakerGenApiDefsC.h``, and ``CameraDefsC.h``.
"""

import ctypes
import ctypes.util
import enum
import logging
import os
import pathlib
import sys
from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt

from frheed.cameras import base
from frheed.core import models

logger = logging.getLogger(__name__)

# Keep Windows DLL directory handles alive and deduplicated for the lifetime of the process.
_DLL_DIR_HANDLES: list[Any] = []
_REGISTERED_DLL_DIRS: set[str] = set()
_LOADED_LIBRARIES: dict[pathlib.Path, ctypes.CDLL] = {}

SPIN_BOOL_FALSE: int = 0
SPIN_BOOL_TRUE: int = 1
EVENT_TIMEOUT_NONE: int = 0
EVENT_TIMEOUT_INFINITE: int = 0xFFFFFFFFFFFFFFFF

# Signed 64-bit integer bounds for GenICam ``int64_t`` writes.
_INT64_MIN: int = -(1 << 63)
_INT64_MAX: int = (1 << 63) - 1

# Default frame acquisition timeout in milliseconds, derived from ``base.DEFAULT_FRAME_TIMEOUT_S``.
_DEFAULT_FRAME_TIMEOUT_MS: int = round(base.DEFAULT_FRAME_TIMEOUT_S * 1000)

# Library discovery constants.
_ENV_DLL_OVERRIDE: str = "SPINNAKER_C_DLL"
_PREFERRED_WIN_DLL: str = "SpinnakerC_v140.dll"
_LINUX_MACOS_LIB_NAME: str = "Spinnaker_C"
_WINDOWS_VS_SUBDIRS: tuple[str, ...] = ("vs2015", "vs2017", "vs2019", "vs2022")

# 32-bit Windows builds use stdcall (ctypes.WinDLL); 64-bit Windows uses the unified ABI (CDLL).
_MAX_32BIT_POINTER: int = 2**32

# Initial C string buffer sizes (bytes) for SpinnakerC string-retrieval calls.
_SHORT_BUF_SIZE: int = 64
_NAME_BUF_SIZE: int = 128
_DEFAULT_BUF_SIZE: int = 256
_LONG_BUF_SIZE: int = 512


class SpinError(enum.IntEnum):
    """Error codes returned by Spinnaker C functions (``spinError``)."""

    SUCCESS = 0

    ERROR = -1001
    NOT_INITIALIZED = -1002
    NOT_IMPLEMENTED = -1003
    RESOURCE_IN_USE = -1004
    ACCESS_DENIED = -1005
    INVALID_HANDLE = -1006
    INVALID_ID = -1007
    NO_DATA = -1008
    INVALID_PARAMETER = -1009
    IO = -1010
    TIMEOUT = -1011
    ABORT = -1012
    INVALID_BUFFER = -1013
    NOT_AVAILABLE = -1014
    INVALID_ADDRESS = -1015
    BUFFER_TOO_SMALL = -1016
    INVALID_INDEX = -1017
    PARSING_CHUNK_DATA = -1018
    INVALID_VALUE = -1019
    RESOURCE_EXHAUSTED = -1020
    OUT_OF_MEMORY = -1021
    BUSY = -1022
    IP_CONFLICT = -1023
    INVALID_CAMERA = -1024

    GENICAM_INVALID_ARGUMENT = -2001
    GENICAM_OUT_OF_RANGE = -2002
    GENICAM_PROPERTY = -2003
    GENICAM_RUN_TIME = -2004
    GENICAM_LOGICAL = -2005
    GENICAM_ACCESS = -2006
    GENICAM_TIMEOUT = -2007
    GENICAM_DYNAMIC_CAST = -2008
    GENICAM_GENERIC = -2009
    GENICAM_BAD_ALLOCATION = -2010

    IM_CONVERT = -3001
    IM_COPY = -3002
    IM_MALLOC = -3003
    IM_NOT_SUPPORTED = -3004
    IM_HISTOGRAM_RANGE = -3005
    IM_HISTOGRAM_MEAN = -3006
    IM_MIN_MAX = -3007
    IM_COLOR_CONVERSION = -3008

    CUSTOM_ID = -10000


class SpinNodeType(enum.IntEnum):
    """GenICam node types (``spinNodeType`` in ``SpinnakerGenApiDefsC.h``)."""

    VALUE = 0
    BASE = 1
    INTEGER = 2
    BOOLEAN = 3
    FLOAT = 4
    COMMAND = 5
    STRING = 6
    REGISTER = 7
    ENUMERATION = 8
    ENUM_ENTRY = 9
    CATEGORY = 10
    PORT = 11
    UNKNOWN = -1


class SpinAccessMode(enum.IntEnum):
    """GenICam node access modes (``spinAccessMode`` in ``SpinnakerGenApiDefsC.h``)."""

    NI = 0
    NA = 1
    WO = 2
    RO = 3
    RW = 4
    UNDEFINED = 5
    CYCLE_DETECT = 6


class SpinImageStatus(enum.IntEnum):
    """Image acquisition status codes (``spinImageStatus`` in ``SpinnakerDefsC.h``)."""

    UNKNOWN_ERROR = -1
    NO_ERROR = 0
    CRC_CHECK_FAILED = 1
    DATA_OVERFLOW = 2
    MISSING_PACKETS = 3
    LEADER_BUFFER_SIZE_INCONSISTENT = 4
    TRAILER_BUFFER_SIZE_INCONSISTENT = 5
    PACKETID_INCONSISTENT = 6
    MISSING_LEADER = 7
    MISSING_TRAILER = 8
    DATA_INCOMPLETE = 9
    INFO_INCONSISTENT = 10
    CHUNK_DATA_INVALID = 11
    NO_SYSTEM_RESOURCES = 12
    GENDC_DATA_INVALID = 13
    GENDC_PART_DATA_INVALID = 14


class SpinPixelFormat(enum.IntEnum):
    """Common pixel format enum ordinals (``spinPixelFormatEnums`` in ``CameraDefsC.h``)."""

    MONO8 = 0
    MONO16 = 1
    RGB8_PACKED = 2
    BAYER_GR8 = 3
    BAYER_RG8 = 4
    BAYER_GB8 = 5
    BAYER_BG8 = 6
    BAYER_GR16 = 7
    BAYER_RG16 = 8
    BAYER_GB16 = 9
    BAYER_BG16 = 10
    MONO12_PACKED = 11
    MONO12P = 19
    BGR8 = 27
    BGRA8 = 28
    MONO10_PACKED = 29
    MONO10P = 34
    MONO10 = 43
    MONO12 = 44
    MONO14 = 45
    RGB8 = 63


_PIXEL_FORMAT_ENUM_TO_NAME: dict[int, str] = {
    SpinPixelFormat.MONO8: "Mono8",
    SpinPixelFormat.MONO16: "Mono16",
    SpinPixelFormat.RGB8_PACKED: "RGB8Packed",
    SpinPixelFormat.BAYER_GR8: "BayerGR8",
    SpinPixelFormat.BAYER_RG8: "BayerRG8",
    SpinPixelFormat.BAYER_GB8: "BayerGB8",
    SpinPixelFormat.BAYER_BG8: "BayerBG8",
    SpinPixelFormat.BAYER_GR16: "BayerGR16",
    SpinPixelFormat.BAYER_RG16: "BayerRG16",
    SpinPixelFormat.BAYER_GB16: "BayerGB16",
    SpinPixelFormat.BAYER_BG16: "BayerBG16",
    SpinPixelFormat.MONO12_PACKED: "Mono12Packed",
    SpinPixelFormat.MONO12P: "Mono12p",
    SpinPixelFormat.BGR8: "BGR8",
    SpinPixelFormat.BGRA8: "BGRa8",
    SpinPixelFormat.MONO10_PACKED: "Mono10Packed",
    SpinPixelFormat.MONO10P: "Mono10p",
    SpinPixelFormat.MONO10: "Mono10",
    SpinPixelFormat.MONO12: "Mono12",
    SpinPixelFormat.MONO14: "Mono14",
    SpinPixelFormat.RGB8: "RGB8",
}

_ACCESS_MODE_MAP: dict[SpinAccessMode, models.CameraAccessMode] = {
    SpinAccessMode.NI: models.CameraAccessMode.NOT_IMPLEMENTED,
    SpinAccessMode.NA: models.CameraAccessMode.NOT_AVAILABLE,
    SpinAccessMode.WO: models.CameraAccessMode.WRITE_ONLY,
    SpinAccessMode.RO: models.CameraAccessMode.READ_ONLY,
    SpinAccessMode.RW: models.CameraAccessMode.READ_WRITE,
}

# Unpacked format specs: pixel_format -> (numpy dtype, bytes_per_pixel, channels, bit_depth).
_UNPACKED_PIXEL_SPECS: dict[str, tuple[type[np.uint8] | type[np.uint16], int, int, int]] = {
    "Mono8": (np.uint8, 1, 1, 8),
    "Mono16": (np.uint16, 2, 1, 16),
    "Mono14": (np.uint16, 2, 1, 14),
    "Mono12": (np.uint16, 2, 1, 12),
    "Mono10": (np.uint16, 2, 1, 10),
    "BayerGR8": (np.uint8, 1, 1, 8),
    "BayerRG8": (np.uint8, 1, 1, 8),
    "BayerGB8": (np.uint8, 1, 1, 8),
    "BayerBG8": (np.uint8, 1, 1, 8),
    "BayerGR16": (np.uint16, 2, 1, 16),
    "BayerRG16": (np.uint16, 2, 1, 16),
    "BayerGB16": (np.uint16, 2, 1, 16),
    "BayerBG16": (np.uint16, 2, 1, 16),
    "RGB8": (np.uint8, 3, 3, 8),
    "RGB8Packed": (np.uint8, 3, 3, 8),
    "BGR8": (np.uint8, 3, 3, 8),
    "BGRa8": (np.uint8, 4, 4, 8),
}


class SpinLibraryVersion(ctypes.Structure):
    """Spinnaker library version struct (``spinLibraryVersion``).

    Attributes:
        major: Major SDK release number.
        minor: Minor SDK release number.
        type: Build type identifier.
        build: Build number.
    """

    _fields_: ClassVar[list[tuple[str, Any]]] = [
        ("major", ctypes.c_uint),
        ("minor", ctypes.c_uint),
        ("type", ctypes.c_uint),
        ("build", ctypes.c_uint),
    ]


def to_camera_access_mode(mode: SpinAccessMode | int) -> models.CameraAccessMode:
    """Convert a ``SpinAccessMode`` integer code to FRHEED's ``CameraAccessMode``.

    Args:
        mode: Spinnaker ``SpinAccessMode`` member or raw integer code.

    Returns:
        Corresponding ``models.CameraAccessMode`` (defaults to ``NOT_AVAILABLE`` for
        unrecognized values).
    """
    try:
        spin_mode = SpinAccessMode(mode)
    except ValueError:
        return models.CameraAccessMode.NOT_AVAILABLE
    return _ACCESS_MODE_MAP.get(spin_mode, models.CameraAccessMode.NOT_AVAILABLE)


def _is_release_spinnaker_c_dll(path: pathlib.Path) -> bool:
    """Return True if *path* is a release SpinnakerC DLL (never a debug ``*d_*`` DLL)."""
    name_lower = path.name.lower()
    if not name_lower.endswith(".dll") or name_lower.startswith("spinnakercd"):
        return False
    return name_lower.startswith("spinnakerc_v") or name_lower == "spinnakerc.dll"


def _register_windows_dll_dirs(
    dll_path: pathlib.Path,
    sdk_root: pathlib.Path | None,
) -> None:
    """Register Spinnaker DLL and GenTL CTI search directories on Windows."""
    candidate_dirs: list[pathlib.Path] = [dll_path.parent]
    cti_dirs: list[pathlib.Path] = []
    if sdk_root is not None:
        toolsets: list[str] = []
        parent_name = dll_path.parent.name
        if parent_name in _WINDOWS_VS_SUBDIRS:
            toolsets.append(parent_name)
        toolsets.extend(ts for ts in _WINDOWS_VS_SUBDIRS if ts not in toolsets)
        candidate_dirs.extend(sdk_root / "bin64" / ts for ts in toolsets)
        candidate_dirs.append(sdk_root / "bin64")
        for ts in toolsets:
            cti_dir = sdk_root / "cti64" / ts
            candidate_dirs.append(cti_dir)
            cti_dirs.append(cti_dir)
        candidate_dirs.append(sdk_root / "cti64")
        cti_dirs.append(sdk_root / "cti64")

    add_dll_dir = getattr(os, "add_dll_directory", None)
    if callable(add_dll_dir):
        for directory in candidate_dirs:
            if not directory.is_dir():
                continue
            resolved = str(directory.resolve())
            norm_key = os.path.normcase(os.path.normpath(resolved))
            if norm_key in _REGISTERED_DLL_DIRS:
                continue
            try:
                _DLL_DIR_HANDLES.append(add_dll_dir(resolved))
                _REGISTERED_DLL_DIRS.add(norm_key)
            except OSError:
                logger.debug("Failed to add DLL directory: %s", resolved)

    existing_gentl = os.environ.get("GENICAM_GENTL64_PATH", "")
    existing_entries = [p for p in existing_gentl.split(os.pathsep) if p]
    existing_norm = {os.path.normcase(os.path.normpath(p)) for p in existing_entries}
    for cti_dir in cti_dirs:
        if not cti_dir.is_dir() or not any(cti_dir.glob("*.cti")):
            continue
        norm = os.path.normcase(os.path.normpath(str(cti_dir)))
        if norm not in existing_norm:
            existing_entries.append(str(cti_dir))
            existing_norm.add(norm)
    if existing_entries:
        os.environ["GENICAM_GENTL64_PATH"] = os.pathsep.join(existing_entries)


def _infer_windows_sdk_root(dll_path: pathlib.Path) -> pathlib.Path | None:
    """Infer the Spinnaker installation root from a DLL path under ``bin64``."""
    for parent in dll_path.parents:
        if (parent / "bin64").is_dir() or (parent / "cti64").is_dir():
            return parent
    return None


def _find_windows_spinnaker_dll() -> pathlib.Path:
    program_files = pathlib.Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
    roots = [
        program_files / "Teledyne" / "Spinnaker",
        program_files / "FLIR Systems" / "Spinnaker",
        program_files / "Point Grey Research" / "Spinnaker",
    ]
    subdirs = [*(pathlib.Path("bin64") / ts for ts in _WINDOWS_VS_SUBDIRS), pathlib.Path("bin64")]
    for root in roots:
        for sub in subdirs:
            search_dir = root / sub
            if not search_dir.is_dir():
                continue
            preferred = search_dir / _PREFERRED_WIN_DLL
            if preferred.is_file():
                return preferred
            release_dlls = sorted(
                (p for p in search_dir.glob("SpinnakerC*.dll") if _is_release_spinnaker_c_dll(p)),
                reverse=True,
            )
            if release_dlls:
                return release_dlls[0]
    raise base.CameraError(
        f"Spinnaker C DLL not found. Install Teledyne Spinnaker SDK or set {_ENV_DLL_OVERRIDE}."
    )


def find_spinnaker_c_library(*, platform: str | None = None) -> pathlib.Path:
    """Locate the native Spinnaker C shared library on the current platform.

    Args:
        platform: Optional ``sys.platform`` override (e.g. ``"win32"``, ``"linux"``, ``"darwin"``).

    Returns:
        Path to the resolved Spinnaker C shared library.

    Raises:
        CameraError: If ``SPINNAKER_C_DLL`` points to a missing file, no Spinnaker C
            library is installed, or the platform is unsupported.
    """
    env_override = os.environ.get(_ENV_DLL_OVERRIDE, "").strip()
    if env_override:
        override_path = pathlib.Path(env_override)
        if override_path.is_file():
            return override_path
        raise base.CameraError(f"{_ENV_DLL_OVERRIDE} points to a missing file: {override_path}")

    plat = sys.platform if platform is None else platform

    if plat == "win32":
        return _find_windows_spinnaker_dll()

    if plat.startswith("linux"):
        candidates = [
            pathlib.Path("/opt/spinnaker/lib/libSpinnaker_C.so"),
            pathlib.Path("/usr/lib/libSpinnaker_C.so"),
            pathlib.Path("/usr/local/lib/libSpinnaker_C.so"),
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        found = ctypes.util.find_library(_LINUX_MACOS_LIB_NAME)
        if found:
            return pathlib.Path(found)
        raise base.CameraError(
            "libSpinnaker_C.so not found. Install Teledyne Spinnaker SDK or set "
            f"{_ENV_DLL_OVERRIDE}."
        )

    if plat == "darwin":
        candidates = [
            pathlib.Path("/usr/local/lib/libSpinnaker_C.dylib"),
            pathlib.Path("/opt/spinnaker/lib/libSpinnaker_C.dylib"),
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        found = ctypes.util.find_library(_LINUX_MACOS_LIB_NAME)
        if found:
            return pathlib.Path(found)
        raise base.CameraError(
            "libSpinnaker_C.dylib not found. Install Teledyne Spinnaker SDK or set "
            f"{_ENV_DLL_OVERRIDE}."
        )

    raise base.CameraError(f"Unsupported platform for Spinnaker C library: {plat}")


def load_spinnaker_c_library(library_path: str | pathlib.Path | None = None) -> ctypes.CDLL:
    """Load the native Spinnaker C shared library and configure search paths.

    Args:
        library_path: Optional explicit path to the Spinnaker C DLL/shared library; if
            ``None``, discovered via ``find_spinnaker_c_library()``.

    Returns:
        Loaded ``ctypes.CDLL`` (or ``ctypes.WinDLL`` on 32-bit Windows).

    Raises:
        CameraError: If the library cannot be found or loaded.
    """
    raw_path = (
        pathlib.Path(library_path) if library_path is not None else find_spinnaker_c_library()
    )
    path = raw_path.resolve() if raw_path.exists() else raw_path
    cached = _LOADED_LIBRARIES.get(path)
    if cached is not None:
        return cached

    if sys.platform == "win32":
        sdk_root = _infer_windows_sdk_root(path)
        _register_windows_dll_dirs(path, sdk_root)
        try:
            loaded: ctypes.CDLL = (
                ctypes.WinDLL(str(path))
                if sys.maxsize <= _MAX_32BIT_POINTER
                else ctypes.CDLL(str(path))
            )
        except OSError as exc:
            raise base.CameraError(f"Failed to load Spinnaker C DLL '{path}': {exc}") from exc
    else:
        try:
            loaded = ctypes.CDLL(str(path))
        except OSError as exc:
            raise base.CameraError(f"Failed to load Spinnaker C library '{path}': {exc}") from exc

    _LOADED_LIBRARIES[path] = loaded
    return loaded


# Mutable C output string buffer pointer type (rejects immutable Python ``bytes``).
_MUTABLE_CHAR_PTR = ctypes.POINTER(ctypes.c_char)

# C prototype table: function_name -> argtypes (all SpinnakerC functions return spinError / c_int)
_FUNCTION_PROTOTYPES: dict[str, list[Any]] = {
    # Error handling
    "spinErrorGetLast": [ctypes.POINTER(ctypes.c_int)],
    "spinErrorGetLastMessage": [_MUTABLE_CHAR_PTR, ctypes.POINTER(ctypes.c_size_t)],
    "spinErrorGetLastFullMessage": [_MUTABLE_CHAR_PTR, ctypes.POINTER(ctypes.c_size_t)],
    # System
    "spinSystemGetInstance": [ctypes.POINTER(ctypes.c_void_p)],
    "spinSystemReleaseInstance": [ctypes.c_void_p],
    "spinSystemGetCameras": [ctypes.c_void_p, ctypes.c_void_p],
    "spinSystemGetCamerasEx": [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_void_p],
    "spinSystemGetLibraryVersion": [ctypes.c_void_p, ctypes.POINTER(SpinLibraryVersion)],
    "spinSystemGetTLNodeMap": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
    # CameraList
    "spinCameraListCreateEmpty": [ctypes.POINTER(ctypes.c_void_p)],
    "spinCameraListDestroy": [ctypes.c_void_p],
    "spinCameraListClear": [ctypes.c_void_p],
    "spinCameraListGetSize": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)],
    "spinCameraListGet": [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)],
    "spinCameraListGetBySerial": [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ],
    # Camera
    "spinCameraInit": [ctypes.c_void_p],
    "spinCameraDeInit": [ctypes.c_void_p],
    "spinCameraRelease": [ctypes.c_void_p],
    "spinCameraIsValid": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)],
    "spinCameraIsInitialized": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)],
    "spinCameraIsStreaming": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)],
    "spinCameraGetNodeMap": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
    "spinCameraGetTLDeviceNodeMap": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
    "spinCameraGetTLStreamNodeMap": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
    "spinCameraBeginAcquisition": [ctypes.c_void_p],
    "spinCameraEndAcquisition": [ctypes.c_void_p],
    "spinCameraGetNextImage": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
    "spinCameraGetNextImageEx": [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p),
    ],
    "spinCameraGetDeviceSerialNumber": [
        ctypes.c_void_p,
        _MUTABLE_CHAR_PTR,
        ctypes.POINTER(ctypes.c_size_t),
    ],
    # Image
    "spinImageRelease": [ctypes.c_void_p],
    "spinImageIsIncomplete": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)],
    "spinImageGetStatus": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)],
    "spinImageGetWidth": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)],
    "spinImageGetHeight": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)],
    "spinImageGetStride": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)],
    "spinImageGetBitsPerPixel": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)],
    "spinImageGetBufferSize": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)],
    "spinImageGetData": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
    "spinImageGetFrameID": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)],
    "spinImageGetTimeStamp": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)],
    "spinImageGetPixelFormat": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)],
    "spinImageGetPixelFormatName": [
        ctypes.c_void_p,
        _MUTABLE_CHAR_PTR,
        ctypes.POINTER(ctypes.c_size_t),
    ],
    # NodeMap
    "spinNodeMapGetNode": [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)],
    "spinNodeMapGetNumNodes": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)],
    "spinNodeMapGetNodeByIndex": [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
    ],
    "spinNodeMapReleaseNode": [ctypes.c_void_p, ctypes.c_void_p],
    # Node
    "spinNodeIsImplemented": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)],
    "spinNodeIsAvailable": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)],
    "spinNodeIsReadable": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)],
    "spinNodeIsWritable": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)],
    "spinNodeGetAccessMode": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)],
    "spinNodeGetType": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)],
    "spinNodeGetName": [ctypes.c_void_p, _MUTABLE_CHAR_PTR, ctypes.POINTER(ctypes.c_size_t)],
    "spinNodeGetDisplayName": [ctypes.c_void_p, _MUTABLE_CHAR_PTR, ctypes.POINTER(ctypes.c_size_t)],
    "spinNodeGetDescription": [ctypes.c_void_p, _MUTABLE_CHAR_PTR, ctypes.POINTER(ctypes.c_size_t)],
    "spinNodeToString": [ctypes.c_void_p, _MUTABLE_CHAR_PTR, ctypes.POINTER(ctypes.c_size_t)],
    "spinNodeFromString": [ctypes.c_void_p, ctypes.c_char_p],
    # Float
    "spinFloatGetValue": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)],
    "spinFloatSetValue": [ctypes.c_void_p, ctypes.c_double],
    "spinFloatGetMin": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)],
    "spinFloatGetMax": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)],
    "spinFloatGetUnit": [ctypes.c_void_p, _MUTABLE_CHAR_PTR, ctypes.POINTER(ctypes.c_size_t)],
    # Integer
    "spinIntegerGetValue": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)],
    "spinIntegerSetValue": [ctypes.c_void_p, ctypes.c_int64],
    "spinIntegerGetMin": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)],
    "spinIntegerGetMax": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)],
    "spinIntegerGetInc": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)],
    # Boolean
    "spinBooleanGetValue": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)],
    "spinBooleanSetValue": [ctypes.c_void_p, ctypes.c_uint8],
    # String
    "spinStringGetValue": [ctypes.c_void_p, _MUTABLE_CHAR_PTR, ctypes.POINTER(ctypes.c_size_t)],
    "spinStringSetValue": [ctypes.c_void_p, ctypes.c_char_p],
    # Enumeration & EnumEntry
    "spinEnumerationGetNumEntries": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)],
    "spinEnumerationGetEntryByIndex": [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
    ],
    "spinEnumerationGetEntryByName": [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ],
    "spinEnumerationGetCurrentEntry": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
    "spinEnumerationReleaseNode": [ctypes.c_void_p, ctypes.c_void_p],
    "spinEnumerationSetIntValue": [ctypes.c_void_p, ctypes.c_int64],
    "spinEnumerationEntryGetIntValue": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)],
    "spinEnumerationEntryGetSymbolic": [
        ctypes.c_void_p,
        _MUTABLE_CHAR_PTR,
        ctypes.POINTER(ctypes.c_size_t),
    ],
    # Command
    "spinCommandExecute": [ctypes.c_void_p],
    "spinCommandIsDone": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)],
}

_TIMEOUT_ERRORS = frozenset({SpinError.TIMEOUT, SpinError.GENICAM_TIMEOUT})
_PARAMETER_ERRORS = frozenset(
    {
        SpinError.INVALID_PARAMETER,
        SpinError.INVALID_VALUE,
        SpinError.GENICAM_INVALID_ARGUMENT,
        SpinError.GENICAM_OUT_OF_RANGE,
        SpinError.GENICAM_ACCESS,
        SpinError.GENICAM_PROPERTY,
    }
)
_NOT_FOUND_ERRORS = frozenset({SpinError.INVALID_CAMERA, SpinError.INVALID_INDEX})


def _validate_unpack_buffer(
    raw: npt.NDArray[np.uint8],
    height: int,
    width: int,
    wire_bits_per_pixel: int,
    fmt_name: str,
) -> tuple[npt.NDArray[np.uint8], int, int]:
    if height <= 0 or width <= 0:
        raise base.CameraError(f"Invalid dimensions for {fmt_name}: height={height}, width={width}")
    flat_raw = raw.ravel()
    n_pixels = height * width
    expected_bytes = (n_pixels * wire_bits_per_pixel + 7) // 8
    if flat_raw.size < expected_bytes:
        raise base.CameraError(
            f"{fmt_name} buffer too small: got {flat_raw.size} bytes, need {expected_bytes}"
        )
    return flat_raw, n_pixels, expected_bytes


def unpack_mono12p(raw: npt.NDArray[np.uint8], height: int, width: int) -> npt.NDArray[np.uint16]:
    """Unpack PFNC ``Mono12p`` (3 bytes -> 2 little-endian 12-bit pixels) to ``uint16``.

    PFNC ``Mono12p`` packs two 12-bit pixels ``(p0, p1)`` into 3 bytes ``[b0, b1, b2]`` as:
    ``p0 = b0 | ((b1 & 0x0F) << 8)``, ``p1 = (b1 >> 4) | (b2 << 4)``.

    Args:
        raw: ``uint8`` byte buffer (flattened if multi-dimensional).
        height: Image height in pixels (``> 0``).
        width: Image width in pixels (``> 0``).

    Returns:
        Unpacked 2D ``uint16`` array of shape ``(height, width)`` with values in ``[0, 4095]``.

    Raises:
        CameraError: If dimensions are non-positive or ``raw`` has too few bytes.
    """
    flat_raw, n_pixels, expected_bytes = _validate_unpack_buffer(raw, height, width, 12, "Mono12p")
    packed = flat_raw[: (n_pixels // 2) * 3].reshape(-1, 3).astype(np.uint16)
    out = np.empty(n_pixels, dtype=np.uint16)
    even_count = (n_pixels // 2) * 2
    out[0:even_count:2] = packed[:, 0] | ((packed[:, 1] & 0x0F) << 8)
    out[1:even_count:2] = (packed[:, 1] >> 4) | (packed[:, 2] << 4)
    if n_pixels % 2 == 1:
        b0 = int(flat_raw[expected_bytes - 2])
        b1 = int(flat_raw[expected_bytes - 1])
        out[-1] = b0 | ((b1 & 0x0F) << 8)
    return out.reshape((height, width))


def unpack_mono12_packed(
    raw: npt.NDArray[np.uint8], height: int, width: int
) -> npt.NDArray[np.uint16]:
    """Unpack GigE Vision ``Mono12Packed`` (3 bytes -> 2 12-bit pixels) to ``uint16``.

    GigE Vision ``Mono12Packed`` packs two 12-bit pixels ``(p0, p1)`` into ``[b0, b1, b2]``
    with MSBs in ``b0``/``b2`` and shared LSB nibbles in ``b1``:
    ``p0 = (b0 << 4) | (b1 & 0x0F)``, ``p1 = (b2 << 4) | (b1 >> 4)``.

    Args:
        raw: ``uint8`` byte buffer (flattened if multi-dimensional).
        height: Image height in pixels (``> 0``).
        width: Image width in pixels (``> 0``).

    Returns:
        Unpacked 2D ``uint16`` array of shape ``(height, width)`` with values in ``[0, 4095]``.

    Raises:
        CameraError: If dimensions are non-positive or ``raw`` has too few bytes.
    """
    flat_raw, n_pixels, expected_bytes = _validate_unpack_buffer(
        raw, height, width, 12, "Mono12Packed"
    )
    packed = flat_raw[: (n_pixels // 2) * 3].reshape(-1, 3).astype(np.uint16)
    out = np.empty(n_pixels, dtype=np.uint16)
    even_count = (n_pixels // 2) * 2
    out[0:even_count:2] = (packed[:, 0] << 4) | (packed[:, 1] & 0x0F)
    out[1:even_count:2] = (packed[:, 2] << 4) | ((packed[:, 1] >> 4) & 0x0F)
    if n_pixels % 2 == 1:
        b0 = int(flat_raw[expected_bytes - 2])
        b1 = int(flat_raw[expected_bytes - 1])
        out[-1] = (b0 << 4) | (b1 & 0x0F)
    return out.reshape((height, width))


def unpack_mono10_packed(
    raw: npt.NDArray[np.uint8], height: int, width: int
) -> npt.NDArray[np.uint16]:
    """Unpack GigE Vision ``Mono10Packed`` (3 bytes -> 2 10-bit pixels) to ``uint16``.

    GigE Vision ``Mono10Packed`` packs two 10-bit pixels ``(p0, p1)`` into ``[b0, b1, b2]``
    with 8 MSBs in ``b0``/``b2`` and 2 LSBs in the low/high nibbles of ``b1``:
    ``p0 = (b0 << 2) | (b1 & 0x03)``, ``p1 = (b2 << 2) | ((b1 >> 4) & 0x03)``.

    Args:
        raw: ``uint8`` byte buffer (flattened if multi-dimensional).
        height: Image height in pixels (``> 0``).
        width: Image width in pixels (``> 0``).

    Returns:
        Unpacked 2D ``uint16`` array of shape ``(height, width)`` with values in ``[0, 1023]``.

    Raises:
        CameraError: If dimensions are non-positive or ``raw`` has too few bytes.
    """
    flat_raw, n_pixels, expected_bytes = _validate_unpack_buffer(
        raw, height, width, 12, "Mono10Packed"
    )
    packed = flat_raw[: (n_pixels // 2) * 3].reshape(-1, 3).astype(np.uint16)
    out = np.empty(n_pixels, dtype=np.uint16)
    even_count = (n_pixels // 2) * 2
    out[0:even_count:2] = (packed[:, 0] << 2) | (packed[:, 1] & 0x03)
    out[1:even_count:2] = (packed[:, 2] << 2) | ((packed[:, 1] >> 4) & 0x03)
    if n_pixels % 2 == 1:
        b0 = int(flat_raw[expected_bytes - 2])
        b1 = int(flat_raw[expected_bytes - 1])
        out[-1] = (b0 << 2) | (b1 & 0x03)
    return out.reshape((height, width))


def unpack_mono10p(raw: npt.NDArray[np.uint8], height: int, width: int) -> npt.NDArray[np.uint16]:
    """Unpack PFNC ``Mono10p`` (5 bytes -> 4 little-endian 10-bit pixels) to ``uint16``.

    Args:
        raw: ``uint8`` byte buffer (flattened if multi-dimensional).
        height: Image height in pixels (``> 0``).
        width: Image width in pixels (``> 0``).

    Returns:
        Unpacked 2D ``uint16`` array of shape ``(height, width)`` with values in ``[0, 1023]``.

    Raises:
        CameraError: If dimensions are non-positive or ``raw`` has too few bytes.
    """
    flat_raw, n_pixels, expected_bytes = _validate_unpack_buffer(raw, height, width, 10, "Mono10p")
    full_groups = n_pixels // 4
    packed = flat_raw[: full_groups * 5].reshape(-1, 5).astype(np.uint16)
    out = np.empty(n_pixels, dtype=np.uint16)
    n_full = full_groups * 4
    out[0:n_full:4] = packed[:, 0] | ((packed[:, 1] & 0x03) << 8)
    out[1:n_full:4] = (packed[:, 1] >> 2) | ((packed[:, 2] & 0x0F) << 6)
    out[2:n_full:4] = (packed[:, 2] >> 4) | ((packed[:, 3] & 0x3F) << 4)
    out[3:n_full:4] = (packed[:, 3] >> 6) | (packed[:, 4] << 2)
    rem = n_pixels - n_full
    if rem:
        tail = flat_raw[full_groups * 5 : expected_bytes]
        bits = int.from_bytes(tail.tobytes(), byteorder="little")
        for idx in range(rem):
            out[n_full + idx] = (bits >> (idx * 10)) & 0x03FF
    return out.reshape((height, width))


# Packed format decoders: pixel_format -> (decoder, wire_bits_per_pixel, effective_bit_depth).
_PACKED_DECODERS: dict[
    str,
    tuple[Callable[[npt.NDArray[np.uint8], int, int], npt.NDArray[np.uint16]], int, int],
] = {
    "Mono12p": (unpack_mono12p, 12, 12),
    "Mono12Packed": (unpack_mono12_packed, 12, 12),
    "Mono10p": (unpack_mono10p, 10, 10),
    "Mono10Packed": (unpack_mono10_packed, 12, 10),
}


def _decode_packed_buffer(
    data_addr: int,
    height: int,
    width: int,
    stride: int,
    buffer_size: int,
    pixel_format: str,
    decoder: Callable[[npt.NDArray[np.uint8], int, int], npt.NDArray[np.uint16]],
    wire_bpp_bits: int,
) -> npt.NDArray[np.uint16]:
    """Decode a contiguous or row-padded packed monochrome buffer into ``uint16``."""
    packed_row_bytes = (width * wire_bpp_bits + 7) // 8
    if 0 < stride < packed_row_bytes:
        raise base.CameraError(
            f"Invalid stride for {pixel_format}: stride={stride} < row_bytes={packed_row_bytes}"
        )
    if stride > packed_row_bytes:
        required_bytes = (height - 1) * stride + packed_row_bytes
        if buffer_size < required_bytes:
            raise base.CameraError(
                f"{pixel_format} buffer too small ({height}x{width}): "
                f"got {buffer_size} bytes, need {required_bytes}"
            )
        c_buf = (ctypes.c_ubyte * required_bytes).from_address(data_addr)
        raw_1d = np.frombuffer(c_buf, dtype=np.uint8)
        out = np.empty((height, width), dtype=np.uint16)
        for row in range(height):
            start = row * stride
            out[row, :] = decoder(raw_1d[start : start + packed_row_bytes], 1, width)[0]
        return out

    raw_buf = (ctypes.c_ubyte * buffer_size).from_address(data_addr)
    raw_bytes = np.frombuffer(raw_buf, dtype=np.uint8).copy()
    return decoder(raw_bytes, height, width)


def _decode_unpacked_buffer(
    data_addr: int,
    height: int,
    width: int,
    channels: int,
    row_bytes: int,
    effective_stride: int,
    buffer_size: int,
    dtype_cls: type[np.uint8] | type[np.uint16],
) -> npt.NDArray[np.uint8 | np.uint16]:
    """Copy contiguous or padded-stride raw pixels from ``data_addr`` into an owned array."""
    required_bytes = (height - 1) * effective_stride + row_bytes
    if buffer_size < required_bytes:
        raise base.CameraError(
            f"Spinnaker image buffer too small ({height}x{width}): "
            f"got {buffer_size} bytes, need {required_bytes}"
        )

    target_shape: tuple[int, ...] = (height, width) if channels == 1 else (height, width, channels)
    if effective_stride == row_bytes:
        c_buf = (ctypes.c_ubyte * required_bytes).from_address(data_addr)
        flat: npt.NDArray[np.uint8 | np.uint16] = np.frombuffer(
            c_buf, dtype=dtype_cls, count=height * width * channels
        ).copy()
        return flat.reshape(target_shape)

    if buffer_size >= height * effective_stride:
        c_buf_full = (ctypes.c_ubyte * (height * effective_stride)).from_address(data_addr)
        rows = (
            np.frombuffer(c_buf_full, dtype=np.uint8)
            .reshape((height, effective_stride))[:, :row_bytes]
            .copy()
        )
    else:
        c_buf_req = (ctypes.c_ubyte * required_bytes).from_address(data_addr)
        raw_1d = np.frombuffer(c_buf_req, dtype=np.uint8)
        rows = np.empty((height, row_bytes), dtype=np.uint8)
        for row in range(height):
            start = row * effective_stride
            rows[row, :] = raw_1d[start : start + row_bytes]

    out: npt.NDArray[np.uint8 | np.uint16] = rows.view(dtype_cls).reshape(target_shape)
    return out


class SpinnakerCLib:
    """ABI-verified Python wrapper around the Spinnaker C shared library.

    Attributes:
        raw: Underlying ``ctypes.CDLL`` (or injected mock library).
    """

    def __init__(
        self,
        lib: Any | None = None,
        *,
        library_path: str | pathlib.Path | None = None,
    ) -> None:
        """Initialize the Spinnaker C wrapper and register C function prototypes.

        Args:
            lib: Optional pre-loaded ``ctypes.CDLL`` or mock object for testing.
            library_path: Optional explicit path to the Spinnaker C shared library.

        Raises:
            CameraError: If ``lib`` is ``None`` and the Spinnaker C library cannot be loaded.
        """
        self._lib: Any = load_spinnaker_c_library(library_path) if lib is None else lib
        self._configure_prototypes()

    @property
    def raw(self) -> Any:
        """Underlying ``ctypes.CDLL`` (or injected mock library)."""
        return self._lib

    def _configure_prototypes(self) -> None:
        for fn_name, argtypes in _FUNCTION_PROTOTYPES.items():
            fn = getattr(self._lib, fn_name, None)
            if fn is None:
                continue
            try:
                fn.argtypes = argtypes
                fn.restype = ctypes.c_int
            except AttributeError:
                # Plain Python callables in unit-test mocks may not support argtypes/restype.
                pass

    def _get_last_error_message(self) -> str:
        fn = getattr(self._lib, "spinErrorGetLastMessage", None)
        if fn is None:
            return ""
        buf = ctypes.create_string_buffer(_LONG_BUF_SIZE)
        buf_len = ctypes.c_size_t(len(buf))
        try:
            err = fn(buf, ctypes.byref(buf_len))
            if err == SpinError.BUFFER_TOO_SMALL:
                new_size = (
                    buf_len.value + 1 if buf_len.value > _LONG_BUF_SIZE else _LONG_BUF_SIZE * 2
                )
                buf = ctypes.create_string_buffer(new_size)
                buf_len = ctypes.c_size_t(new_size)
                err = fn(buf, ctypes.byref(buf_len))
        except (ctypes.ArgumentError, OSError, TypeError, ValueError):
            return ""
        if err != SpinError.SUCCESS:
            return ""
        return self._decode_buffer(buf, buf_len.value)

    @staticmethod
    def _decode_buffer(buf: ctypes.Array[ctypes.c_char], reported_len: int) -> str:
        raw_bytes = buf.raw[: min(reported_len, len(buf))] if reported_len > 0 else buf.value
        null_idx = raw_bytes.find(b"\x00")
        if null_idx != -1:
            raw_bytes = raw_bytes[:null_idx]
        return raw_bytes.decode("utf-8", errors="replace")

    def check_error(self, err: int, op: str) -> None:
        """Validate a Spinnaker C return code and raise a typed ``CameraError`` on failure.

        Args:
            err: ``spinError`` integer return code.
            op: Operation name included in the exception message.

        Raises:
            CameraTimeoutError: On timeout error codes.
            CameraParameterError: On invalid parameter/GenICam access error codes.
            CameraNotFoundError: On invalid camera/index error codes.
            CameraError: On any other non-zero Spinnaker error code.
        """
        if err == SpinError.SUCCESS:
            return
        try:
            parsed = SpinError(err)
            err_enum: SpinError | None = parsed
            err_name = parsed.name
        except ValueError:
            err_enum = None
            err_name = f"UNKNOWN({err})"

        detail = self._get_last_error_message()
        msg = f"{op} failed with Spinnaker error {err_name} ({err})"
        if detail:
            msg = f"{msg}: {detail}"

        if err_enum in _TIMEOUT_ERRORS:
            raise base.CameraTimeoutError(msg)
        if err_enum in _PARAMETER_ERRORS:
            raise base.CameraParameterError(msg)
        if err_enum in _NOT_FOUND_ERRORS:
            raise base.CameraNotFoundError(msg)
        raise base.CameraError(msg)

    def _call(self, fn: Callable[..., int], *args: Any, op: str) -> None:
        self.check_error(fn(*args), op)

    def _get_bool(self, fn: Callable[..., int], *args: Any, op: str) -> bool:
        val = ctypes.c_uint8(0)
        self.check_error(fn(*args, ctypes.byref(val)), op)
        return bool(val.value)

    def _get_size_t(self, fn: Callable[..., int], *args: Any, op: str) -> int:
        val = ctypes.c_size_t(0)
        self.check_error(fn(*args, ctypes.byref(val)), op)
        return val.value

    def _get_uint64(self, fn: Callable[..., int], *args: Any, op: str) -> int:
        val = ctypes.c_uint64(0)
        self.check_error(fn(*args, ctypes.byref(val)), op)
        return val.value

    def _get_int64(self, fn: Callable[..., int], *args: Any, op: str, default: int = 0) -> int:
        val = ctypes.c_int64(default)
        self.check_error(fn(*args, ctypes.byref(val)), op)
        return val.value

    def _get_double(self, fn: Callable[..., int], *args: Any, op: str) -> float:
        val = ctypes.c_double(0.0)
        self.check_error(fn(*args, ctypes.byref(val)), op)
        return val.value

    def _get_handle(
        self,
        fn: Callable[..., int],
        *args: Any,
        op: str,
        allow_null: bool = False,
    ) -> ctypes.c_void_p:
        handle = ctypes.c_void_p()
        self.check_error(fn(*args, ctypes.byref(handle)), op)
        if not allow_null and not handle.value:
            raise base.CameraError(f"{op} returned a NULL handle")
        return handle

    def _read_string(
        self,
        fn: Callable[..., int],
        *args: Any,
        op: str,
        initial_size: int = _DEFAULT_BUF_SIZE,
    ) -> str:
        buf = ctypes.create_string_buffer(initial_size)
        buf_len = ctypes.c_size_t(initial_size)
        err = fn(*args, buf, ctypes.byref(buf_len))
        if err == SpinError.BUFFER_TOO_SMALL:
            needed = buf_len.value
            if needed <= initial_size:
                req_len = ctypes.c_size_t(0)
                fn(*args, None, ctypes.byref(req_len))
                needed = req_len.value
            new_size = needed + 1 if needed > initial_size else initial_size * 2
            buf = ctypes.create_string_buffer(new_size)
            buf_len = ctypes.c_size_t(new_size)
            err = fn(*args, buf, ctypes.byref(buf_len))
        self.check_error(err, op)
        return self._decode_buffer(buf, buf_len.value)

    # ------------------------------------------------------------------
    # System & CameraList lifecycle
    # ------------------------------------------------------------------

    def system_get_instance(self) -> ctypes.c_void_p:
        """Acquire the singleton Spinnaker system handle."""
        return self._get_handle(self._lib.spinSystemGetInstance, op="spinSystemGetInstance")

    def system_release_instance(self, h_sys: ctypes.c_void_p) -> None:
        """Release a Spinnaker system handle."""
        self._call(self._lib.spinSystemReleaseInstance, h_sys, op="spinSystemReleaseInstance")

    def system_get_library_version(self, h_sys: ctypes.c_void_p) -> tuple[int, int, int, int]:
        """Return the Spinnaker library version as ``(major, minor, type, build)``."""
        ver = SpinLibraryVersion()
        self._call(
            self._lib.spinSystemGetLibraryVersion,
            h_sys,
            ctypes.byref(ver),
            op="spinSystemGetLibraryVersion",
        )
        return (ver.major, ver.minor, ver.type, ver.build)

    def system_get_cameras(
        self,
        h_sys: ctypes.c_void_p,
        h_cam_list: ctypes.c_void_p,
        *,
        update_interfaces: bool = True,
        update_cameras: bool = True,
    ) -> None:
        """Populate a camera list handle with detected Spinnaker cameras.

        Args:
            h_sys: Spinnaker system handle.
            h_cam_list: Empty camera list handle to populate.
            update_interfaces: If True, refresh transport-layer interfaces before scanning.
            update_cameras: If True, refresh camera lists on each interface.
        """
        fn_ex = getattr(self._lib, "spinSystemGetCamerasEx", None)
        if fn_ex is not None:
            self._call(
                fn_ex,
                h_sys,
                SPIN_BOOL_TRUE if update_interfaces else SPIN_BOOL_FALSE,
                SPIN_BOOL_TRUE if update_cameras else SPIN_BOOL_FALSE,
                h_cam_list,
                op="spinSystemGetCamerasEx",
            )
            return
        self._call(self._lib.spinSystemGetCameras, h_sys, h_cam_list, op="spinSystemGetCameras")

    def camera_list_create_empty(self) -> ctypes.c_void_p:
        """Allocate an empty Spinnaker camera list handle."""
        return self._get_handle(self._lib.spinCameraListCreateEmpty, op="spinCameraListCreateEmpty")

    def camera_list_clear(self, h_cam_list: ctypes.c_void_p) -> None:
        """Remove all camera references from a camera list handle."""
        self._call(self._lib.spinCameraListClear, h_cam_list, op="spinCameraListClear")

    def camera_list_destroy(self, h_cam_list: ctypes.c_void_p) -> None:
        """Destroy a Spinnaker camera list handle."""
        self._call(self._lib.spinCameraListDestroy, h_cam_list, op="spinCameraListDestroy")

    def camera_list_get_size(self, h_cam_list: ctypes.c_void_p) -> int:
        """Return the number of cameras in a camera list handle."""
        return self._get_size_t(
            self._lib.spinCameraListGetSize, h_cam_list, op="spinCameraListGetSize"
        )

    def camera_list_get(self, h_cam_list: ctypes.c_void_p, index: int) -> ctypes.c_void_p:
        """Return the camera handle at ``index`` in a camera list.

        Args:
            h_cam_list: Populated camera list handle.
            index: Zero-based camera index.

        Returns:
            Non-null Spinnaker camera handle.

        Raises:
            CameraNotFoundError: If ``index`` is negative, out of range, or yields a NULL handle.
        """
        if index < 0:
            raise base.CameraNotFoundError(f"Camera index must be non-negative, got {index}")
        h_cam = self._get_handle(
            self._lib.spinCameraListGet,
            h_cam_list,
            index,
            op=f"spinCameraListGet({index})",
            allow_null=True,
        )
        if not h_cam.value:
            raise base.CameraNotFoundError(f"Camera at index {index} returned a NULL handle")
        return h_cam

    def camera_list_get_by_serial(
        self, h_cam_list: ctypes.c_void_p, serial: str
    ) -> ctypes.c_void_p | None:
        """Return the camera handle matching ``serial``, or ``None`` if not found.

        Args:
            h_cam_list: Populated camera list handle.
            serial: Device serial number string.

        Returns:
            Matching camera handle, or ``None`` if absent.
        """
        h_cam = self._get_handle(
            self._lib.spinCameraListGetBySerial,
            h_cam_list,
            serial.encode("utf-8"),
            op=f"spinCameraListGetBySerial({serial!r})",
            allow_null=True,
        )
        return h_cam if h_cam.value else None

    # ------------------------------------------------------------------
    # Camera lifecycle & acquisition
    # ------------------------------------------------------------------

    def camera_init(self, h_cam: ctypes.c_void_p) -> None:
        """Initialize a Spinnaker camera for configuration and acquisition."""
        self._call(self._lib.spinCameraInit, h_cam, op="spinCameraInit")

    def camera_deinit(self, h_cam: ctypes.c_void_p) -> None:
        """Deinitialize a Spinnaker camera."""
        self._call(self._lib.spinCameraDeInit, h_cam, op="spinCameraDeInit")

    def camera_release(self, h_cam: ctypes.c_void_p) -> None:
        """Release a Spinnaker camera handle."""
        self._call(self._lib.spinCameraRelease, h_cam, op="spinCameraRelease")

    def camera_is_valid(self, h_cam: ctypes.c_void_p) -> bool:
        """Return True if the camera handle is valid."""
        return self._get_bool(self._lib.spinCameraIsValid, h_cam, op="spinCameraIsValid")

    def camera_is_initialized(self, h_cam: ctypes.c_void_p) -> bool:
        """Return True if the camera is currently initialized."""
        return self._get_bool(
            self._lib.spinCameraIsInitialized, h_cam, op="spinCameraIsInitialized"
        )

    def camera_is_streaming(self, h_cam: ctypes.c_void_p) -> bool:
        """Return True if the camera is currently streaming images."""
        return self._get_bool(self._lib.spinCameraIsStreaming, h_cam, op="spinCameraIsStreaming")

    def camera_get_node_map(self, h_cam: ctypes.c_void_p) -> ctypes.c_void_p:
        """Return the GenICam camera nodemap handle."""
        return self._get_handle(self._lib.spinCameraGetNodeMap, h_cam, op="spinCameraGetNodeMap")

    def camera_get_tl_device_node_map(self, h_cam: ctypes.c_void_p) -> ctypes.c_void_p:
        """Return the transport-layer device nodemap handle."""
        return self._get_handle(
            self._lib.spinCameraGetTLDeviceNodeMap, h_cam, op="spinCameraGetTLDeviceNodeMap"
        )

    def camera_get_tl_stream_node_map(self, h_cam: ctypes.c_void_p) -> ctypes.c_void_p:
        """Return the transport-layer stream nodemap handle."""
        return self._get_handle(
            self._lib.spinCameraGetTLStreamNodeMap, h_cam, op="spinCameraGetTLStreamNodeMap"
        )

    def camera_begin_acquisition(self, h_cam: ctypes.c_void_p) -> None:
        """Start image acquisition on the camera."""
        self._call(self._lib.spinCameraBeginAcquisition, h_cam, op="spinCameraBeginAcquisition")

    def camera_end_acquisition(self, h_cam: ctypes.c_void_p) -> None:
        """Stop image acquisition on the camera."""
        self._call(self._lib.spinCameraEndAcquisition, h_cam, op="spinCameraEndAcquisition")

    def camera_get_next_image_ex(
        self, h_cam: ctypes.c_void_p, timeout_ms: int = _DEFAULT_FRAME_TIMEOUT_MS
    ) -> ctypes.c_void_p:
        """Retrieve the next acquired image handle within ``timeout_ms`` milliseconds.

        Args:
            h_cam: Initialized streaming camera handle.
            timeout_ms: Maximum wait time in milliseconds (clamped to
                ``[0, EVENT_TIMEOUT_INFINITE]``).

        Returns:
            Non-null Spinnaker image handle (caller must call ``image_release``).

        Raises:
            CameraTimeoutError: If no image arrives before ``timeout_ms``.
            CameraError: If the SDK returns an error or a NULL handle.
        """
        clamped_ms = min(max(0, timeout_ms), EVENT_TIMEOUT_INFINITE)
        return self._get_handle(
            self._lib.spinCameraGetNextImageEx,
            h_cam,
            clamped_ms,
            op=f"spinCameraGetNextImageEx(timeout_ms={clamped_ms})",
        )

    # ------------------------------------------------------------------
    # Image access & pixel decoding
    # ------------------------------------------------------------------

    def image_release(self, h_img: ctypes.c_void_p) -> None:
        """Release an acquired Spinnaker image buffer back to the SDK."""
        self._call(self._lib.spinImageRelease, h_img, op="spinImageRelease")

    def image_is_incomplete(self, h_img: ctypes.c_void_p) -> bool:
        """Return True if the acquired image is incomplete."""
        return self._get_bool(self._lib.spinImageIsIncomplete, h_img, op="spinImageIsIncomplete")

    def image_get_status(self, h_img: ctypes.c_void_p) -> SpinImageStatus:
        """Return the ``SpinImageStatus`` code of an acquired image."""
        status = ctypes.c_int(0)
        self._call(
            self._lib.spinImageGetStatus, h_img, ctypes.byref(status), op="spinImageGetStatus"
        )
        try:
            return SpinImageStatus(status.value)
        except ValueError:
            return SpinImageStatus.UNKNOWN_ERROR

    def image_get_width(self, h_img: ctypes.c_void_p) -> int:
        """Return the image width in pixels."""
        return self._get_size_t(self._lib.spinImageGetWidth, h_img, op="spinImageGetWidth")

    def image_get_height(self, h_img: ctypes.c_void_p) -> int:
        """Return the image height in pixels."""
        return self._get_size_t(self._lib.spinImageGetHeight, h_img, op="spinImageGetHeight")

    def image_get_stride(self, h_img: ctypes.c_void_p) -> int:
        """Return the image row stride in bytes, or ``0`` if unavailable."""
        fn = getattr(self._lib, "spinImageGetStride", None)
        if fn is None:
            return 0
        return self._get_size_t(fn, h_img, op="spinImageGetStride")

    def image_get_bits_per_pixel(self, h_img: ctypes.c_void_p) -> int:
        """Return bits per pixel for an image, or ``0`` if unavailable."""
        fn = getattr(self._lib, "spinImageGetBitsPerPixel", None)
        if fn is None:
            return 0
        return self._get_size_t(fn, h_img, op="spinImageGetBitsPerPixel")

    def image_get_buffer_size(self, h_img: ctypes.c_void_p) -> int:
        """Return the size of the image pixel buffer in bytes."""
        return self._get_size_t(
            self._lib.spinImageGetBufferSize, h_img, op="spinImageGetBufferSize"
        )

    def image_get_data_ptr(self, h_img: ctypes.c_void_p) -> int:
        """Return the raw memory address of the image pixel buffer.

        Args:
            h_img: Active Spinnaker image handle.

        Returns:
            Non-zero memory address of the pixel buffer.

        Raises:
            CameraError: If ``spinImageGetData`` fails or returns a NULL pointer.
        """
        ptr = self._get_handle(
            self._lib.spinImageGetData, h_img, op="spinImageGetData", allow_null=True
        )
        if not ptr.value:
            raise base.CameraError("spinImageGetData returned a NULL data pointer")
        return ptr.value

    def image_get_frame_id(self, h_img: ctypes.c_void_p) -> int:
        """Return the hardware frame ID of the image."""
        return self._get_uint64(self._lib.spinImageGetFrameID, h_img, op="spinImageGetFrameID")

    def image_get_timestamp(self, h_img: ctypes.c_void_p) -> int:
        """Return the hardware timestamp of the image in nanoseconds."""
        return self._get_uint64(self._lib.spinImageGetTimeStamp, h_img, op="spinImageGetTimeStamp")

    def image_get_pixel_format_name(self, h_img: ctypes.c_void_p) -> str:
        """Return the symbolic pixel format name for an image."""
        fn = getattr(self._lib, "spinImageGetPixelFormatName", None)
        if fn is not None:
            try:
                name = self._read_string(
                    fn,
                    h_img,
                    op="spinImageGetPixelFormatName",
                    initial_size=_SHORT_BUF_SIZE,
                )
                if name:
                    return name
            except base.CameraError:
                pass
        pf = ctypes.c_int(0)
        self._call(
            self._lib.spinImageGetPixelFormat,
            h_img,
            ctypes.byref(pf),
            op="spinImageGetPixelFormat",
        )
        return _PIXEL_FORMAT_ENUM_TO_NAME.get(pf.value, f"Unknown({pf.value})")

    def image_to_array(
        self, h_img: ctypes.c_void_p
    ) -> tuple[npt.NDArray[np.uint8 | np.uint16], int, str]:
        """Copy pixel bytes from a Spinnaker image buffer into an owned NumPy array.

        Must be called while ``h_img`` is valid (before ``image_release``).

        Args:
            h_img: Active Spinnaker image handle.

        Returns:
            Tuple ``(array, bit_depth, pixel_format_name)``.

        Raises:
            CameraError: If image dimensions are invalid, the pixel format is unsupported,
                or the buffer is smaller than required.
        """
        width = self.image_get_width(h_img)
        height = self.image_get_height(h_img)
        if width <= 0 or height <= 0:
            raise base.CameraError(f"Invalid image dimensions: width={width}, height={height}")

        pixel_format = self.image_get_pixel_format_name(h_img)
        buffer_size = self.image_get_buffer_size(h_img)
        stride = self.image_get_stride(h_img)
        data_addr = self.image_get_data_ptr(h_img)

        packed_entry = _PACKED_DECODERS.get(pixel_format)
        if packed_entry is not None:
            decoder, wire_bpp_bits, bit_depth = packed_entry
            arr = _decode_packed_buffer(
                data_addr,
                height,
                width,
                stride,
                buffer_size,
                pixel_format,
                decoder,
                wire_bpp_bits,
            )
            return (arr, bit_depth, pixel_format)

        spec = _UNPACKED_PIXEL_SPECS.get(pixel_format)
        if spec is None:
            bpp_bits = self.image_get_bits_per_pixel(h_img)
            if pixel_format.startswith(("Mono", "Bayer")) and bpp_bits == 8:
                spec = (np.uint8, 1, 1, 8)
            elif pixel_format.startswith(("Mono", "Bayer")) and bpp_bits == 16:
                spec = (np.uint16, 2, 1, 16)
            else:
                raise base.CameraError(
                    f"Unsupported Spinnaker pixel format '{pixel_format}' (bpp={bpp_bits})"
                )

        dtype_cls, bytes_per_pixel, channels, bit_depth = spec
        row_bytes = width * bytes_per_pixel
        if 0 < stride < row_bytes:
            raise base.CameraError(
                f"Invalid stride for {pixel_format}: stride={stride} < row_bytes={row_bytes}"
            )
        effective_stride = stride if stride > 0 else row_bytes
        arr = _decode_unpacked_buffer(
            data_addr,
            height,
            width,
            channels,
            row_bytes,
            effective_stride,
            buffer_size,
            dtype_cls,
        )
        return (arr, bit_depth, pixel_format)

    # ------------------------------------------------------------------
    # GenApi NodeMap & Node helpers
    # ------------------------------------------------------------------

    def node_map_get_node(self, h_node_map: ctypes.c_void_p, name: str) -> ctypes.c_void_p | None:
        """Look up a GenApi node handle by name, or return ``None`` if absent.

        Args:
            h_node_map: GenApi nodemap handle.
            name: Node name string.

        Returns:
            Node handle, or ``None`` if not implemented/available.
        """
        h_node = ctypes.c_void_p()
        err = self._lib.spinNodeMapGetNode(h_node_map, name.encode("utf-8"), ctypes.byref(h_node))
        if err in (SpinError.NOT_AVAILABLE, SpinError.NOT_IMPLEMENTED, SpinError.INVALID_PARAMETER):
            return None
        self.check_error(err, f"spinNodeMapGetNode({name!r})")
        return h_node if h_node.value else None

    def node_map_get_num_nodes(self, h_node_map: ctypes.c_void_p) -> int:
        """Return the total number of nodes in a GenApi nodemap."""
        return self._get_size_t(
            self._lib.spinNodeMapGetNumNodes, h_node_map, op="spinNodeMapGetNumNodes"
        )

    def node_map_get_node_by_index(
        self, h_node_map: ctypes.c_void_p, index: int
    ) -> ctypes.c_void_p | None:
        """Return the GenApi node handle at ``index``, or ``None`` if NULL.

        Args:
            h_node_map: GenApi nodemap handle.
            index: Zero-based node index.

        Returns:
            GenApi node handle, or ``None`` if NULL.

        Raises:
            CameraNotFoundError: If ``index`` is negative or out of range.
        """
        if index < 0:
            raise base.CameraNotFoundError(f"Node index must be non-negative, got {index}")
        h_node = self._get_handle(
            self._lib.spinNodeMapGetNodeByIndex,
            h_node_map,
            index,
            op=f"spinNodeMapGetNodeByIndex({index})",
            allow_null=True,
        )
        return h_node if h_node.value else None

    def node_map_release_node(self, h_node_map: ctypes.c_void_p, h_node: ctypes.c_void_p) -> None:
        """Release a GenApi node handle obtained from a nodemap."""
        fn = getattr(self._lib, "spinNodeMapReleaseNode", None)
        if fn is None or not h_node.value:
            return
        err = fn(h_node_map, h_node)
        if err != SpinError.SUCCESS:
            logger.debug("spinNodeMapReleaseNode returned non-zero error code %s", err)

    def node_is_implemented(self, h_node: ctypes.c_void_p) -> bool:
        """Return True if a GenApi node is implemented."""
        return self._get_bool(self._lib.spinNodeIsImplemented, h_node, op="spinNodeIsImplemented")

    def node_is_available(self, h_node: ctypes.c_void_p) -> bool:
        """Return True if a GenApi node is currently available."""
        return self._get_bool(self._lib.spinNodeIsAvailable, h_node, op="spinNodeIsAvailable")

    def node_is_readable(self, h_node: ctypes.c_void_p) -> bool:
        """Return True if a GenApi node is currently readable."""
        return self._get_bool(self._lib.spinNodeIsReadable, h_node, op="spinNodeIsReadable")

    def node_is_writable(self, h_node: ctypes.c_void_p) -> bool:
        """Return True if a GenApi node is currently writable."""
        return self._get_bool(self._lib.spinNodeIsWritable, h_node, op="spinNodeIsWritable")

    def node_get_access_mode(self, h_node: ctypes.c_void_p) -> SpinAccessMode:
        """Return the ``SpinAccessMode`` of a GenApi node."""
        mode = ctypes.c_int(SpinAccessMode.NA)
        self._call(
            self._lib.spinNodeGetAccessMode,
            h_node,
            ctypes.byref(mode),
            op="spinNodeGetAccessMode",
        )
        try:
            return SpinAccessMode(mode.value)
        except ValueError:
            return SpinAccessMode.UNDEFINED

    def node_get_type(self, h_node: ctypes.c_void_p) -> SpinNodeType:
        """Return the ``SpinNodeType`` of a GenApi node."""
        node_type = ctypes.c_int(SpinNodeType.UNKNOWN)
        self._call(
            self._lib.spinNodeGetType,
            h_node,
            ctypes.byref(node_type),
            op="spinNodeGetType",
        )
        try:
            return SpinNodeType(node_type.value)
        except ValueError:
            return SpinNodeType.UNKNOWN

    def node_get_name(self, h_node: ctypes.c_void_p) -> str:
        """Return the internal name of a GenApi node."""
        return self._read_string(
            self._lib.spinNodeGetName, h_node, op="spinNodeGetName", initial_size=_NAME_BUF_SIZE
        )

    def node_get_display_name(self, h_node: ctypes.c_void_p) -> str:
        """Return the human-readable display name of a GenApi node."""
        return self._read_string(
            self._lib.spinNodeGetDisplayName,
            h_node,
            op="spinNodeGetDisplayName",
            initial_size=_NAME_BUF_SIZE,
        )

    def node_get_description(self, h_node: ctypes.c_void_p) -> str:
        """Return the description string of a GenApi node."""
        return self._read_string(
            self._lib.spinNodeGetDescription,
            h_node,
            op="spinNodeGetDescription",
            initial_size=_LONG_BUF_SIZE,
        )

    def node_to_string(self, h_node: ctypes.c_void_p) -> str:
        """Read a GenApi node value formatted as a string."""
        return self._read_string(
            self._lib.spinNodeToString,
            h_node,
            op="spinNodeToString",
            initial_size=_DEFAULT_BUF_SIZE,
        )

    def node_from_string(self, h_node: ctypes.c_void_p, value: str) -> None:
        """Set a GenApi node value from its string representation.

        Args:
            h_node: GenApi node handle.
            value: String representation to parse and assign.
        """
        self._call(
            self._lib.spinNodeFromString,
            h_node,
            value.encode("utf-8"),
            op=f"spinNodeFromString({value!r})",
        )

    # Float node helpers
    def float_get_value(self, h_node: ctypes.c_void_p) -> float:
        """Read the value of a GenApi float node."""
        return self._get_double(self._lib.spinFloatGetValue, h_node, op="spinFloatGetValue")

    def float_set_value(self, h_node: ctypes.c_void_p, value: float) -> None:
        """Write a value to a GenApi float node.

        Args:
            h_node: GenApi float node handle.
            value: Floating-point value to write.
        """
        self._call(self._lib.spinFloatSetValue, h_node, value, op=f"spinFloatSetValue({value})")

    def float_get_min(self, h_node: ctypes.c_void_p) -> float:
        """Return the minimum allowed value of a GenApi float node."""
        return self._get_double(self._lib.spinFloatGetMin, h_node, op="spinFloatGetMin")

    def float_get_max(self, h_node: ctypes.c_void_p) -> float:
        """Return the maximum allowed value of a GenApi float node."""
        return self._get_double(self._lib.spinFloatGetMax, h_node, op="spinFloatGetMax")

    def float_get_unit(self, h_node: ctypes.c_void_p) -> str:
        """Return the engineering unit string of a GenApi float node."""
        fn = getattr(self._lib, "spinFloatGetUnit", None)
        if fn is None:
            return ""
        return self._read_string(fn, h_node, op="spinFloatGetUnit", initial_size=_SHORT_BUF_SIZE)

    # Integer node helpers
    def integer_get_value(self, h_node: ctypes.c_void_p) -> int:
        """Read the value of a GenApi integer node."""
        return self._get_int64(self._lib.spinIntegerGetValue, h_node, op="spinIntegerGetValue")

    def integer_set_value(self, h_node: ctypes.c_void_p, value: int) -> None:
        """Write a value to a GenApi integer node.

        Args:
            h_node: GenApi integer node handle.
            value: Signed 64-bit integer value to write.

        Raises:
            CameraParameterError: If ``value`` exceeds signed 64-bit integer bounds.
        """
        if not (_INT64_MIN <= value <= _INT64_MAX):
            raise base.CameraParameterError(f"Integer value {value} out of int64 range")
        self._call(self._lib.spinIntegerSetValue, h_node, value, op=f"spinIntegerSetValue({value})")

    def integer_get_min(self, h_node: ctypes.c_void_p) -> int:
        """Return the minimum allowed value of a GenApi integer node."""
        return self._get_int64(self._lib.spinIntegerGetMin, h_node, op="spinIntegerGetMin")

    def integer_get_max(self, h_node: ctypes.c_void_p) -> int:
        """Return the maximum allowed value of a GenApi integer node."""
        return self._get_int64(self._lib.spinIntegerGetMax, h_node, op="spinIntegerGetMax")

    def integer_get_inc(self, h_node: ctypes.c_void_p) -> int:
        """Return the step increment of a GenApi integer node."""
        return self._get_int64(
            self._lib.spinIntegerGetInc, h_node, op="spinIntegerGetInc", default=1
        )

    # Boolean node helpers
    def boolean_get_value(self, h_node: ctypes.c_void_p) -> bool:
        """Read the value of a GenApi boolean node."""
        return self._get_bool(self._lib.spinBooleanGetValue, h_node, op="spinBooleanGetValue")

    def boolean_set_value(self, h_node: ctypes.c_void_p, *, value: bool) -> None:
        """Write a value to a GenApi boolean node.

        Args:
            h_node: GenApi boolean node handle.
            value: Boolean value to write.
        """
        self._call(
            self._lib.spinBooleanSetValue,
            h_node,
            SPIN_BOOL_TRUE if value else SPIN_BOOL_FALSE,
            op=f"spinBooleanSetValue({value})",
        )

    # String node helpers
    def string_get_value(self, h_node: ctypes.c_void_p) -> str:
        """Read the value of a GenApi string node."""
        return self._read_string(
            self._lib.spinStringGetValue,
            h_node,
            op="spinStringGetValue",
            initial_size=_DEFAULT_BUF_SIZE,
        )

    def string_set_value(self, h_node: ctypes.c_void_p, value: str) -> None:
        """Write a value to a GenApi string node.

        Args:
            h_node: GenApi string node handle.
            value: UTF-8 string value to write.
        """
        self._call(
            self._lib.spinStringSetValue,
            h_node,
            value.encode("utf-8"),
            op=f"spinStringSetValue({value!r})",
        )

    # Enumeration node helpers
    def _enumeration_release_entry(
        self, h_enum_node: ctypes.c_void_p, h_entry: ctypes.c_void_p
    ) -> None:
        fn = getattr(self._lib, "spinEnumerationReleaseNode", None)
        if fn is None or not h_entry.value:
            return
        err = fn(h_enum_node, h_entry)
        if err != SpinError.SUCCESS:
            logger.debug("spinEnumerationReleaseNode returned non-zero error code %s", err)

    def enumeration_get_current_symbolic(self, h_enum_node: ctypes.c_void_p) -> str:
        """Return the symbolic name of the active enumeration entry.

        Args:
            h_enum_node: GenApi enumeration node handle.

        Returns:
            Symbolic name of the active enumeration entry.

        Raises:
            CameraParameterError: If the active entry handle is NULL.
        """
        h_entry = self._get_handle(
            self._lib.spinEnumerationGetCurrentEntry,
            h_enum_node,
            op="spinEnumerationGetCurrentEntry",
            allow_null=True,
        )
        if not h_entry.value:
            raise base.CameraParameterError("Enumeration current entry returned a NULL handle")
        try:
            return self._read_string(
                self._lib.spinEnumerationEntryGetSymbolic,
                h_entry,
                op="spinEnumerationEntryGetSymbolic",
                initial_size=_NAME_BUF_SIZE,
            )
        finally:
            self._enumeration_release_entry(h_enum_node, h_entry)

    def enumeration_get_choices(self, h_enum_node: ctypes.c_void_p) -> tuple[str, ...]:
        """Return all available and readable symbolic choices of an enumeration node."""
        count = self._get_size_t(
            self._lib.spinEnumerationGetNumEntries,
            h_enum_node,
            op="spinEnumerationGetNumEntries",
        )

        choices: list[str] = []
        for idx in range(count):
            h_entry = ctypes.c_void_p()
            err = self._lib.spinEnumerationGetEntryByIndex(h_enum_node, idx, ctypes.byref(h_entry))
            if err != SpinError.SUCCESS or not h_entry.value:
                continue
            try:
                if not self.node_is_available(h_entry) or not self.node_is_readable(h_entry):
                    continue
                symbolic = self._read_string(
                    self._lib.spinEnumerationEntryGetSymbolic,
                    h_entry,
                    op="spinEnumerationEntryGetSymbolic",
                    initial_size=_NAME_BUF_SIZE,
                )
                if symbolic:
                    choices.append(symbolic)
            except base.CameraError:
                continue
            finally:
                self._enumeration_release_entry(h_enum_node, h_entry)
        return tuple(choices)

    def enumeration_set_by_name(self, h_enum_node: ctypes.c_void_p, symbolic: str) -> None:
        """Select an enumeration entry by its symbolic name.

        Args:
            h_enum_node: GenApi enumeration node handle.
            symbolic: Symbolic name of the desired entry (e.g. ``"Continuous"``).

        Raises:
            CameraParameterError: If the entry is missing, unavailable, or rejected.
        """
        h_entry = ctypes.c_void_p()
        err = self._lib.spinEnumerationGetEntryByName(
            h_enum_node, symbolic.encode("utf-8"), ctypes.byref(h_entry)
        )
        if err in (SpinError.NOT_AVAILABLE, SpinError.NOT_IMPLEMENTED):
            raise base.CameraParameterError(f"Enumeration entry '{symbolic}' is not available")
        self.check_error(err, f"spinEnumerationGetEntryByName({symbolic!r})")
        if not h_entry.value:
            raise base.CameraParameterError(f"Enumeration entry '{symbolic}' not found")
        try:
            if not self.node_is_available(h_entry) or not self.node_is_readable(h_entry):
                raise base.CameraParameterError(f"Enumeration entry '{symbolic}' is not available")
            int_val = self._get_int64(
                self._lib.spinEnumerationEntryGetIntValue,
                h_entry,
                op=f"spinEnumerationEntryGetIntValue({symbolic!r})",
            )
        finally:
            self._enumeration_release_entry(h_enum_node, h_entry)

        self.enumeration_set_int_value(h_enum_node, int_val)

    def enumeration_set_int_value(self, h_enum_node: ctypes.c_void_p, value: int) -> None:
        """Select an enumeration entry by its integer value.

        Args:
            h_enum_node: GenApi enumeration node handle.
            value: Signed 64-bit integer value of the enumeration entry.

        Raises:
            CameraParameterError: If ``value`` exceeds signed 64-bit integer bounds or is
                unavailable/invalid.
        """
        if not (_INT64_MIN <= value <= _INT64_MAX):
            raise base.CameraParameterError(f"Enumeration value {value} out of int64 range")
        err = self._lib.spinEnumerationSetIntValue(h_enum_node, value)
        if err in (SpinError.NOT_AVAILABLE, SpinError.NOT_IMPLEMENTED):
            raise base.CameraParameterError(f"Enumeration value {value} is not available")
        self.check_error(err, f"spinEnumerationSetIntValue({value})")

    # Command node helpers
    def command_execute(self, h_cmd_node: ctypes.c_void_p) -> None:
        """Trigger execution of a GenApi command node."""
        self._call(self._lib.spinCommandExecute, h_cmd_node, op="spinCommandExecute")

    def command_is_done(self, h_cmd_node: ctypes.c_void_p) -> bool:
        """Return True if a GenApi command node has finished executing."""
        return self._get_bool(self._lib.spinCommandIsDone, h_cmd_node, op="spinCommandIsDone")
