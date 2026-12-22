"""Immutable domain models shared across FRHEED core, camera, and service layers.

Zero UI or hardware-SDK dependencies are permitted in this module.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

GrayImage = npt.NDArray[np.uint8 | np.uint16]
AnyImage = npt.NDArray[np.generic]


class CameraAccessMode(enum.Enum):
    """Access permissions for a camera parameter."""

    NOT_IMPLEMENTED = "not_implemented"
    NOT_AVAILABLE = "not_available"
    WRITE_ONLY = "write_only"
    READ_ONLY = "read_only"
    READ_WRITE = "read_write"

    @property
    def readable(self) -> bool:
        """Whether the parameter value can be read."""
        return self in (CameraAccessMode.READ_ONLY, CameraAccessMode.READ_WRITE)

    @property
    def writable(self) -> bool:
        """Whether the parameter value can be modified."""
        return self in (CameraAccessMode.WRITE_ONLY, CameraAccessMode.READ_WRITE)


@dataclass(frozen=True, slots=True)
class CameraInfo:
    """Static metadata describing a discovered camera device."""

    camera_id: str
    backend: str  # e.g., "spinnaker", "usb", "synthetic", "replay"
    name: str
    vendor: str = ""
    model: str = ""
    serial: str = ""
    interface_type: str = ""  # e.g., "GigEVision", "USB3Vision", "USB", "Virtual"
    ip_address: str | None = None
    access_status: str = ""


@dataclass(frozen=True, slots=True)
class CameraParameter:
    """Description and current value of a camera configuration parameter."""

    name: str
    value_type: str  # "float", "int", "bool", "str", "enum", "command"
    access: CameraAccessMode
    value: float | int | bool | str | None = None
    display_name: str = ""
    description: str = ""
    unit: str = ""
    min_value: float | int | None = None
    max_value: float | int | None = None
    choices: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Frame:
    """An immutable raw camera frame in native sensor coordinates."""

    data: npt.NDArray[np.uint8 | np.uint16]
    timestamp_s: float
    frame_id: int
    bit_depth: int = 8
    hardware_timestamp_ns: int | None = None
    pixel_format: str = "Mono8"
    source_id: str = ""

    @property
    def height(self) -> int:
        """Sensor frame height in pixels."""
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        """Sensor frame width in pixels."""
        return int(self.data.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        """Sensor dimensions as (height, width)."""
        return (self.height, self.width)

    @property
    def max_possible_value(self) -> int:
        """Maximum representable pixel count for ``bit_depth``."""
        return (1 << self.bit_depth) - 1


@dataclass(frozen=True, slots=True)
class RectRoi:
    """Axis-aligned rectangular ROI in native sensor pixel coordinates."""

    roi_id: str
    x1: float
    y1: float
    x2: float
    y2: float
    label: str = ""
    color_hex: str = "#E69F00"

    def normalized_bounds(self) -> tuple[float, float, float, float]:
        """Return (xmin, ymin, xmax, ymax) with xmin <= xmax and ymin <= ymax."""
        return (
            min(self.x1, self.x2),
            min(self.y1, self.y2),
            max(self.x1, self.x2),
            max(self.y1, self.y2),
        )


@dataclass(frozen=True, slots=True)
class EllipseRoi:
    """Axis-aligned elliptical ROI in native sensor pixel coordinates."""

    roi_id: str
    x1: float
    y1: float
    x2: float
    y2: float
    label: str = ""
    color_hex: str = "#56B4E9"

    def normalized_bounds(self) -> tuple[float, float, float, float]:
        """Return (xmin, ymin, xmax, ymax) with xmin <= xmax and ymin <= ymax."""
        return (
            min(self.x1, self.x2),
            min(self.y1, self.y2),
            max(self.x1, self.x2),
            max(self.y1, self.y2),
        )


@dataclass(frozen=True, slots=True)
class LineRoi:
    """Directed line-profile ROI from (x1, y1) to (x2, y2) in sensor pixel coordinates."""

    roi_id: str
    x1: float
    y1: float
    x2: float
    y2: float
    width_px: float = 1.0
    label: str = ""
    color_hex: str = "#009E73"

    @property
    def length_px(self) -> float:
        """Euclidean length of the line ROI in sensor pixels."""
        return float(np.hypot(self.x2 - self.x1, self.y2 - self.y1))


Roi = RectRoi | EllipseRoi | LineRoi


@dataclass(frozen=True, slots=True)
class RoiStats:
    """Intensity statistics extracted from a 2D ROI on a single frame."""

    roi_id: str
    timestamp_s: float
    mean: float
    total: float
    min_value: float
    max_value: float
    std: float
    pixel_count: int
    saturated_fraction: float


@dataclass(frozen=True, slots=True)
class LineProfileResult:
    """1D intensity profile sampled along a directed LineRoi."""

    roi_id: str
    timestamp_s: float
    positions_px: npt.NDArray[np.float64]
    intensities: npt.NDArray[np.float64]
    width_px: float


@dataclass(frozen=True, slots=True)
class OscillationResult:
    """Spectral and growth-rate analysis result for a RHEED intensity time series."""

    frequencies_hz: npt.NDArray[np.float64]
    power: npt.NDArray[np.float64]
    peak_frequencies_hz: tuple[float, ...]
    dominant_frequency_hz: float | None
    method: str  # "fft" or "lombscargle"
    sampling_jitter_cv: float
    warnings: tuple[str, ...] = field(default_factory=tuple)
