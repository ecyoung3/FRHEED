"""Immutable domain models shared across FRHEED core, camera, and service layers."""

import dataclasses
import enum

import numpy as np
import numpy.typing as npt

GrayImage = npt.NDArray[np.uint8 | np.uint16]
AnyImage = npt.NDArray[np.generic]


class CameraAccessMode(enum.Enum):
    """Access permissions for a camera configuration parameter.

    Attributes:
        NOT_IMPLEMENTED: Parameter is not implemented by the camera.
        NOT_AVAILABLE: Parameter exists but is currently unavailable.
        WRITE_ONLY: Parameter can only be written.
        READ_ONLY: Parameter can only be read.
        READ_WRITE: Parameter supports both read and write operations.
    """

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


class SpectrumMethod(enum.StrEnum):
    """Spectral estimation method for RHEED intensity oscillations.

    Attributes:
        AUTO: Select ``FFT`` for uniform timestamps and ``LOMB_SCARGLE`` otherwise.
        FFT: Zero-padded, Hann-windowed real FFT.
        LOMB_SCARGLE: Normalized Lomb-Scargle periodogram for non-uniform timestamps.
    """

    AUTO = "auto"
    FFT = "fft"
    LOMB_SCARGLE = "lombscargle"


@dataclasses.dataclass(frozen=True, slots=True)
class CameraInfo:
    """Static metadata describing a discovered camera device.

    Attributes:
        camera_id: Unique backend-scoped camera identifier.
        backend: Camera backend name (e.g. ``"spinnaker"``, ``"usb"``, ``"synthetic"``).
        name: Human-readable display name for the device.
        vendor: Camera manufacturer name, if reported.
        model: Camera model string, if reported.
        serial: Device serial number, if reported.
        interface_type: Transport type (e.g. ``"GigEVision"``, ``"USB3Vision"``, ``"USB"``).
        ip_address: IPv4 address for GigE Vision cameras, or ``None``.
        access_status: Backend access status description (e.g. ``"ReadWrite"``).
    """

    camera_id: str
    backend: str
    name: str
    vendor: str = ""
    model: str = ""
    serial: str = ""
    interface_type: str = ""
    ip_address: str | None = None
    access_status: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class CameraParameter:
    """Description and current value of a camera configuration parameter.

    Attributes:
        name: Canonical GenICam or backend parameter key.
        value_type: Parameter data type (``"float"``, ``"int"``, ``"bool"``, ``"str"``,
            ``"enum"``, or ``"command"``).
        access: Current read/write access mode.
        value: Current parameter value, or ``None`` if unreadable.
        display_name: Human-readable label for UI display.
        description: Detailed parameter help text.
        unit: Physical unit string (e.g. ``"us"``, ``"dB"``, ``"Hz"``).
        min_value: Minimum permitted numeric value, or ``None``.
        max_value: Maximum permitted numeric value, or ``None``.
        choices: Valid symbolic entries for enum parameters.
    """

    name: str
    value_type: str
    access: CameraAccessMode
    value: float | int | bool | str | None = None
    display_name: str = ""
    description: str = ""
    unit: str = ""
    min_value: float | int | None = None
    max_value: float | int | None = None
    choices: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class Frame:
    """An immutable raw camera frame in native sensor coordinates.

    Attributes:
        data: 2D monochrome pixel array of shape ``(height, width)`` in pixels.
        timestamp_s: Monotonic host capture timestamp in seconds.
        frame_id: Sequential frame counter assigned by the camera or driver.
        bit_depth: Effective ADC bit depth per pixel (e.g. ``8``, ``10``, ``12``, ``16``).
        hardware_timestamp_ns: Optional camera hardware timestamp in nanoseconds.
        pixel_format: Pixel encoding name (e.g. ``"Mono8"``, ``"Mono12"``).
        source_id: Identifier of the originating camera source.
    """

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
        """Sensor dimensions as ``(height, width)`` in pixels."""
        return (self.height, self.width)

    @property
    def max_possible_value(self) -> int:
        """Maximum representable pixel count for ``bit_depth`` (ADU)."""
        return (1 << self.bit_depth) - 1


@dataclasses.dataclass(frozen=True, slots=True)
class RoiStats:
    """Intensity statistics extracted from an ROI on a single frame.

    Attributes:
        roi_id: Identifier of the ROI that produced these statistics.
        timestamp_s: Frame capture timestamp in seconds.
        mean: Arithmetic mean pixel intensity (ADU).
        total: Sum of pixel intensities inside the ROI (ADU).
        min_value: Minimum pixel intensity inside the ROI (ADU).
        max_value: Maximum pixel intensity inside the ROI (ADU).
        std: Standard deviation of pixel intensities inside the ROI (ADU).
        pixel_count: Number of valid pixels (or samples) evaluated.
        saturated_fraction: Fraction of pixels in ``[0, 1]`` at or above full-scale bit depth.
    """

    roi_id: str
    timestamp_s: float
    mean: float
    total: float
    min_value: float
    max_value: float
    std: float
    pixel_count: int
    saturated_fraction: float


@dataclasses.dataclass(frozen=True, slots=True)
class LineProfileResult:
    """1D intensity profile sampled along a directed ``LineRoi``.

    Attributes:
        roi_id: Identifier of the originating ``LineRoi``.
        timestamp_s: Frame capture timestamp in seconds.
        positions_px: 1D array of sample distances from ``(x1, y1)`` in pixels.
        intensities: 1D array of sampled (and strip-averaged) intensities (ADU).
        width_px: Perpendicular averaging strip width in pixels.
    """

    roi_id: str
    timestamp_s: float
    positions_px: npt.NDArray[np.float64]
    intensities: npt.NDArray[np.float64]
    width_px: float


@dataclasses.dataclass(frozen=True, slots=True)
class OscillationResult:
    """Spectral and growth-rate analysis result for a RHEED intensity time series.

    Attributes:
        frequencies_hz: 1D frequency grid in Hz.
        power: 1D spectral power array aligned with ``frequencies_hz``.
        peak_frequencies_hz: Detected and sub-bin refined peak frequencies in Hz, sorted
            from strongest to weakest power.
        dominant_frequency_hz: Strongest detected oscillation frequency in Hz, or ``None``
            if no significant peak was found.
        method: Spectral method actually executed (``FFT`` or ``LOMB_SCARGLE``).
        sampling_jitter_cv: Dimensionless coefficient of variation ``std(dt) / mean(dt)``
            of inter-frame timestamp intervals.
        warnings: Human-readable diagnostic warnings (e.g. jitter, dropped frames,
            short cycle count, or Nyquist proximity).
    """

    frequencies_hz: npt.NDArray[np.float64]
    power: npt.NDArray[np.float64]
    peak_frequencies_hz: tuple[float, ...]
    dominant_frequency_hz: float | None
    method: SpectrumMethod
    sampling_jitter_cv: float
    warnings: tuple[str, ...] = dataclasses.field(default_factory=tuple)
