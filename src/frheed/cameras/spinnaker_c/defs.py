"""C-ABI enums, structs, prototypes, and shared-library loader for Spinnaker C.

Function signatures and enum values match Teledyne/FLIR Spinnaker C SDK headers:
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
from typing import Any, ClassVar

import numpy as np

from frheed.cameras import base
from frheed.core import models

logger = logging.getLogger(__name__)

# Keep Windows DLL dir handles alive and deduplicated for process lifetime
_DLL_DIR_HANDLES: list[Any] = []
_REGISTERED_DLL_DIRS: set[str] = set()
_LOADED_LIBRARIES: dict[pathlib.Path, ctypes.CDLL] = {}

SPIN_BOOL_FALSE: int = 0
SPIN_BOOL_TRUE: int = 1
EVENT_TIMEOUT_NONE: int = 0
EVENT_TIMEOUT_INFINITE: int = 0xFFFFFFFFFFFFFFFF

# Signed 64-bit bounds for GenICam int64_t writes
INT64_MIN: int = -(1 << 63)
INT64_MAX: int = (1 << 63) - 1

# Default frame timeout (ms), derived from base.DEFAULT_FRAME_TIMEOUT_S
DEFAULT_FRAME_TIMEOUT_MS: int = round(base.DEFAULT_FRAME_TIMEOUT_S * 1000)

# Initial C string buffer sizes (bytes) for SpinnakerC calls
SHORT_BUF_SIZE: int = 64
NAME_BUF_SIZE: int = 128
DEFAULT_BUF_SIZE: int = 256
LONG_BUF_SIZE: int = 512

# Library discovery constants
_ENV_DLL_OVERRIDE: str = "SPINNAKER_C_DLL"
_PREFERRED_WIN_DLL: str = "SpinnakerC_v140.dll"
_LINUX_MACOS_LIB_NAME: str = "Spinnaker_C"
_WINDOWS_VS_SUBDIRS: tuple[str, ...] = ("vs2015", "vs2017", "vs2019", "vs2022")

# 32-bit Windows uses stdcall (WinDLL); 64-bit uses CDLL
_MAX_32BIT_POINTER: int = 2**32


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


PIXEL_FORMAT_ENUM_TO_NAME: dict[int, str] = {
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

# Unpacked specs: pixel_format -> (dtype, bytes_per_pixel, channels, bit_depth)
UNPACKED_PIXEL_SPECS: dict[str, tuple[type[np.uint8] | type[np.uint16], int, int, int]] = {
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


# Mutable C output char* type (rejects immutable Python bytes)
_MUTABLE_CHAR_PTR = ctypes.POINTER(ctypes.c_char)

# C prototype table: function_name -> argtypes (all SpinnakerC functions return spinError / c_int)
FUNCTION_PROTOTYPES: dict[str, list[Any]] = {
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

TIMEOUT_ERRORS: frozenset[SpinError] = frozenset({SpinError.TIMEOUT, SpinError.GENICAM_TIMEOUT})
PARAMETER_ERRORS: frozenset[SpinError] = frozenset(
    {
        SpinError.INVALID_PARAMETER,
        SpinError.INVALID_VALUE,
        SpinError.GENICAM_INVALID_ARGUMENT,
        SpinError.GENICAM_OUT_OF_RANGE,
        SpinError.GENICAM_ACCESS,
        SpinError.GENICAM_PROPERTY,
    }
)
NOT_FOUND_ERRORS: frozenset[SpinError] = frozenset(
    {SpinError.INVALID_CAMERA, SpinError.INVALID_INDEX}
)
