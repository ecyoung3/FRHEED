"""Deterministic synthetic RHEED camera implementing ``CameraSource``.

Generates monochrome 2D RHEED diffraction frames modeled as:

    I(x, y, t) = G * (I_static(x, y) + w_spec * M(t) * S(x, y)) + noise

where ``I_static`` combines a dark floor, diffuse inelastic scattering halo, integer-order
Gaussian streaks, and optional fractional reconstruction streaks masked by a smooth sample
shadow edge; ``S(x, y)`` is the localized specular spot; ``M(t)`` applies exponential
baseline drift and damped sinusoidal intensity oscillations at ``growth_rate_ml_s``; and
``G`` scales by exposure and dB gain relative to nominal settings.
"""

import enum
import math
import time
import types
from typing import Self

import numpy as np
import numpy.typing as npt

from frheed.cameras import base
from frheed.core import config, models

# Min synthetic sensor dim (px) for streaks and shadow edge
_MIN_SENSOR_DIM_PX: int = 16
_HALO_MIN_SIGMA_PX: float = 20.0
_MIN_STREAK_SPACING_PX: float = 8.0
_STREAK_CLIP_SIGMAS: float = 4.0  # skip streaks whose centers lie > 4 sigma outside sensor
_NOMINAL_EXPOSURE_US: float = 10_000.0  # unity gain reference exposure (10 ms)
_MAX_8BIT: float = 255.0
_MAX_16BIT: float = 65535.0


class SyntheticPixelFormat(enum.StrEnum):
    """Supported monochrome output formats for ``SyntheticRheedCamera``.

    Attributes:
        MONO8: 8-bit unsigned monochrome (``uint8``, 0..255 ADU).
        MONO16: 16-bit unsigned monochrome (``uint16``, 0..65535 ADU).
    """

    MONO8 = "Mono8"
    MONO16 = "Mono16"


class SyntheticRheedCamera:
    """Headless virtual RHEED camera for offline testing and pipeline development.

    Attributes:
        info: Static ``CameraInfo`` metadata for this virtual camera.
        is_open: Whether the synthetic camera is currently open.
        is_streaming: Whether frame synthesis is active.
        sensor_shape: Sensor dimensions as ``(height, width)`` in pixels.
        real_fps: Measured sliding-window frame rate in Hz.
        incomplete_frame_count: Cumulative incomplete frame count (always ``0``).
        specular_position: ``(x, y)`` center coordinates of the specular spot in pixels.
        shadow_edge_y: Vertical position of the sample shadow edge in pixels.
    """

    def __init__(
        self,
        *,
        shape: tuple[int, int] = (480, 640),
        fps: float = 30.0,
        growth_rate_ml_s: float = 0.5,
        damping_tau_s: float = 20.0,
        baseline_decay_tau_s: float = 40.0,
        oscillation_amplitude: float = 0.35,
        oscillation_phase_rad: float = 0.0,
        streak_spacing_px: float | None = None,
        reconstruction_order: int = 2,
        shadow_edge_y: float | None = None,
        specular_position: tuple[float, float] | None = None,
        exposure_us: float = _NOMINAL_EXPOSURE_US,
        gain_db: float = 0.0,
        noise_std: float = 1.5,
        enable_shot_noise: bool = True,
        pixel_format: SyntheticPixelFormat | str = SyntheticPixelFormat.MONO8,
        seed: int | None = 42,
        realtime: bool = False,
        camera_id: str = "synthetic:rheed0",
        name: str = "Synthetic RHEED Camera",
    ) -> None:
        """Initialize a synthetic RHEED camera.

        Args:
            shape: Sensor ``(height, width)`` in pixels (each ``>= 16``).
            fps: Simulated acquisition frame rate in Hz (``> 0``).
            growth_rate_ml_s: Specular oscillation frequency in monolayers per second (ML/s).
            damping_tau_s: Exponential oscillation damping time constant in seconds.
            baseline_decay_tau_s: Slow background decay time constant in seconds.
            oscillation_amplitude: Relative peak oscillation modulation depth.
            oscillation_phase_rad: Initial oscillation phase in radians.
            streak_spacing_px: Horizontal spacing between integer-order streaks in pixels
                (defaults to ``min(80.0, width)``).
            reconstruction_order: Fractional surface reconstruction order (1=1x, 2=2x, 4=4x).
            shadow_edge_y: Optional shadow-edge row coordinate in pixels.
            specular_position: Optional ``(x, y)`` specular spot center in pixels.
            exposure_us: Simulated exposure time in microseconds (nominal ``10_000`` us).
            gain_db: Simulated amplifier gain in dB (nominal ``0`` dB).
            noise_std: Gaussian readout noise standard deviation (8-bit ADU equivalent).
            enable_shot_noise: If True, include Poisson photon shot noise when ``noise_std > 0``.
            pixel_format: Output bit depth (``SyntheticPixelFormat.MONO8`` or ``MONO16``).
            seed: Optional RNG seed for deterministic frame generation.
            realtime: If True, sleep in ``read_frame`` to pace wall-clock output at ``fps``.
            camera_id: Camera identifier string.
            name: Human-readable display name.

        Raises:
            ValueError: If ``shape`` is smaller than ``(16, 16)``, any numeric parameter is
                non-finite or out of range, or ``pixel_format`` is unsupported.
        """
        height, width = shape
        if (
            isinstance(height, bool)
            or isinstance(width, bool)
            or height < _MIN_SENSOR_DIM_PX
            or width < _MIN_SENSOR_DIM_PX
        ):
            raise ValueError(
                f"Synthetic camera shape must be at least "
                f"({_MIN_SENSOR_DIM_PX}, {_MIN_SENSOR_DIM_PX}), got {shape}"
            )
        try:
            pf_enum = SyntheticPixelFormat(pixel_format)
        except ValueError as exc:
            raise ValueError(
                f"pixel_format must be 'Mono8' or 'Mono16', got {pixel_format!r}"
            ) from exc

        def _check_init_float(param_name: str, val: object, lo: float, hi: float) -> float:
            if isinstance(val, bool) or not isinstance(val, int | float):
                raise ValueError(f"{param_name} must be float/int, got {type(val).__name__}")
            fval = float(val)
            if not math.isfinite(fval) or fval < lo or fval > hi:
                raise ValueError(f"{param_name} must be finite and in [{lo}, {hi}], got {val!r}")
            return fval

        validated_fps = _check_init_float("fps", fps, 0.1, 500.0)
        validated_growth = _check_init_float("growth_rate_ml_s", growth_rate_ml_s, 0.0, 20.0)
        validated_damping = _check_init_float("damping_tau_s", damping_tau_s, 0.1, 10_000.0)
        validated_baseline_tau = _check_init_float(
            "baseline_decay_tau_s", baseline_decay_tau_s, 0.0, 10_000.0
        )
        validated_osc_amp = _check_init_float(
            "oscillation_amplitude", oscillation_amplitude, 0.0, 1.0
        )
        if isinstance(oscillation_phase_rad, bool) or not math.isfinite(oscillation_phase_rad):
            raise ValueError(f"oscillation_phase_rad must be finite, got {oscillation_phase_rad!r}")
        resolved_spacing = (
            min(80.0, float(width)) if streak_spacing_px is None else streak_spacing_px
        )
        validated_spacing = _check_init_float(
            "streak_spacing_px", resolved_spacing, _MIN_STREAK_SPACING_PX, float(width)
        )
        if (
            isinstance(reconstruction_order, bool)
            or not isinstance(reconstruction_order, int)
            or reconstruction_order < 1
            or reconstruction_order > 8
        ):
            raise ValueError(
                f"reconstruction_order must be int in [1, 8], got {reconstruction_order!r}"
            )
        validated_exposure = _check_init_float("exposure_us", exposure_us, 10.0, 1_000_000.0)
        validated_gain = _check_init_float("gain_db", gain_db, 0.0, 48.0)
        validated_noise = _check_init_float("noise_std", noise_std, 0.0, 100.0)

        resolved_shadow_y = 0.78 * height if shadow_edge_y is None else shadow_edge_y
        if isinstance(resolved_shadow_y, bool) or not math.isfinite(resolved_shadow_y):
            raise ValueError(f"shadow_edge_y must be finite, got {shadow_edge_y!r}")

        resolved_spec_pos = (
            (width / 2.0, 0.35 * height)
            if specular_position is None
            else (specular_position[0], specular_position[1])
        )
        if any(isinstance(c, bool) or not math.isfinite(c) for c in resolved_spec_pos):
            raise ValueError(
                f"specular_position coordinates must be finite, got {specular_position!r}"
            )

        self._height = height
        self._width = width
        self._fps = validated_fps
        self._growth_rate_ml_s = validated_growth
        self._damping_tau_s = validated_damping
        self._baseline_decay_tau_s = validated_baseline_tau
        self._oscillation_amplitude = validated_osc_amp
        self._oscillation_phase_rad = float(oscillation_phase_rad)
        self._streak_spacing_px = validated_spacing
        self._reconstruction_order = reconstruction_order
        self._shadow_edge_y = float(resolved_shadow_y)
        self._specular_position = (float(resolved_spec_pos[0]), float(resolved_spec_pos[1]))
        self._exposure_us = validated_exposure
        self._gain_db = validated_gain
        self._noise_std = validated_noise
        self._enable_shot_noise = enable_shot_noise
        self._pixel_format = pf_enum
        self._seed = seed
        self._realtime = realtime

        self._is_open = False
        self._is_streaming = False
        self._frame_counter = 0
        self._incomplete_frame_count = 0
        self._start_time_s = 0.0
        self._sim_elapsed_s = 0.0
        self._next_deadline_s = 0.0
        self._fps_tracker = base.FpsTracker()
        self._rng: np.random.Generator = np.random.default_rng(self._seed)

        self._info = models.CameraInfo(
            camera_id=camera_id,
            backend="synthetic",
            name=name,
            vendor=config.APP_NAME,
            model="VirtualRHEED",
            serial="SYNTH-0001",
            interface_type="Virtual",
            ip_address=None,
            access_status="ReadWrite",
        )

        self._static_field: npt.NDArray[np.float32] = np.empty((height, width), dtype=np.float32)
        self._specular_profile: npt.NDArray[np.float32] = np.empty(
            (height, width), dtype=np.float32
        )
        self._rebuild_spatial_templates()

    def _rebuild_spatial_templates(self) -> None:
        """Precompute the static diffraction pattern basis for fast per-frame rendering."""
        h, w = self._height, self._width
        yy, xx = np.ogrid[0:h, 0:w]
        y_f = yy.astype(np.float32)
        x_f = xx.astype(np.float32)

        spec_x, spec_y = self._specular_position

        edge_sigma = max(2.0, 0.025 * h)
        # Clip logistic exponent to avoid float32 exp() overflow
        shadow_arg = np.clip((y_f - self._shadow_edge_y) / edge_sigma, -40.0, 40.0)
        shadow_mask = (1.0 / (1.0 + np.exp(shadow_arg))).astype(np.float32)

        halo_y = max(0.0, self._shadow_edge_y - 0.18 * h)
        halo_sx = max(_HALO_MIN_SIGMA_PX, 0.32 * w)
        halo_sy = max(_HALO_MIN_SIGMA_PX, 0.28 * h)
        halo = 0.16 * np.exp(
            -0.5 * (((x_f - spec_x) / halo_sx) ** 2 + ((y_f - halo_y) / halo_sy) ** 2)
        )

        # Blend streak y-center 60% from specular y toward shadow_edge_y
        streak_center_y = 0.60 * self._shadow_edge_y + 0.40 * spec_y
        streak_sy = max(12.0, 0.26 * self._shadow_edge_y)
        vertical_env = np.exp(-0.5 * ((y_f - streak_center_y) / streak_sy) ** 2)

        spacing = max(_MIN_STREAK_SPACING_PX, self._streak_spacing_px)
        int_sigma_x = max(1.8, min(6.0, 0.055 * spacing))
        streaks = np.zeros((h, w), dtype=np.float32)
        max_order = max(1, math.ceil(max(spec_x, w - spec_x) / spacing))
        for k in range(-max_order, max_order + 1):
            xk = spec_x + k * spacing
            if (
                xk < -_STREAK_CLIP_SIGMAS * int_sigma_x
                or xk > w + _STREAK_CLIP_SIGMAS * int_sigma_x
            ):
                continue
            amp = 0.30 * (0.68 ** abs(k))  # monotonic falloff at higher diffraction orders
            profile_x = np.exp(-0.5 * ((x_f - xk) / int_sigma_x) ** 2)
            streaks += (amp * profile_x * vertical_env).astype(np.float32)

        order = max(1, self._reconstruction_order)
        if order > 1:
            frac_sigma_x = max(1.3, 0.75 * int_sigma_x)
            for k in range(-max_order, max_order):
                for m in range(1, order):
                    xf = spec_x + (k + m / order) * spacing
                    if (
                        xf < -_STREAK_CLIP_SIGMAS * frac_sigma_x
                        or xf > w + _STREAK_CLIP_SIGMAS * frac_sigma_x
                    ):
                        continue
                    dist_orders = abs(k + m / order)
                    amp = 0.10 * (0.72**dist_orders)
                    profile_x = np.exp(-0.5 * ((x_f - xf) / frac_sigma_x) ** 2)
                    streaks += (amp * profile_x * vertical_env).astype(np.float32)

        dark_offset = np.float32(0.025)
        self._static_field = (dark_offset + (halo + streaks) * shadow_mask).astype(np.float32)

        spec_sx = max(2.5, min(10.0, 0.08 * spacing))
        spec_sy = max(3.0, 0.035 * h)
        spec_spot = np.exp(
            -0.5 * (((x_f - spec_x) / spec_sx) ** 2 + ((y_f - spec_y) / spec_sy) ** 2)
        )
        self._specular_profile = (spec_spot * shadow_mask).astype(np.float32)

    def _reset_simulation_clock(self) -> None:
        self._frame_counter = 0
        self._start_time_s = time.perf_counter()
        self._sim_elapsed_s = 0.0
        self._next_deadline_s = self._start_time_s
        self._rng = np.random.default_rng(self._seed)
        self._fps_tracker.reset()

    def _require_open(self) -> None:
        if not self._is_open:
            raise base.CameraError("Synthetic camera must be open to access parameters.")

    @property
    def info(self) -> models.CameraInfo:
        """Metadata describing this synthetic camera."""
        return self._info

    @property
    def is_open(self) -> bool:
        """Whether the synthetic camera is currently open."""
        return self._is_open

    @property
    def is_streaming(self) -> bool:
        """Whether synthetic frame generation is active."""
        return self._is_streaming

    @property
    def sensor_shape(self) -> tuple[int, int]:
        """Sensor frame dimensions as ``(height, width)`` in pixels."""
        return (self._height, self._width)

    @property
    def real_fps(self) -> float:
        """Measured sliding-window frame rate in Hz."""
        return self._fps_tracker.fps

    @property
    def incomplete_frame_count(self) -> int:
        """Cumulative count of incomplete frames (always ``0``)."""
        return self._incomplete_frame_count

    @property
    def specular_position(self) -> tuple[float, float]:
        """``(x, y)`` center coordinates of the oscillating specular spot in pixels."""
        return self._specular_position

    @property
    def shadow_edge_y(self) -> float:
        """Vertical coordinate of the sample shadow edge in pixels."""
        return self._shadow_edge_y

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

    def open(self) -> None:
        """Mark the synthetic camera as open."""
        self._is_open = True

    def start(self) -> None:
        """Reset simulation state and start frame generation.

        Raises:
            CameraError: If the camera has not been opened.
        """
        if not self._is_open:
            raise base.CameraError("Synthetic camera must be opened before starting acquisition.")
        if self._is_streaming:
            return
        self._reset_simulation_clock()
        self._is_streaming = True

    def stop(self) -> None:
        """Stop frame generation and reset FPS tracking."""
        self._is_streaming = False
        self._fps_tracker.reset()

    def close(self) -> None:
        """Stop acquisition and close the synthetic camera."""
        self.stop()
        self._is_open = False

    def read_frame(
        self,
        timeout_s: float = base.DEFAULT_FRAME_TIMEOUT_S,
        *,
        complete_only: bool = True,
    ) -> models.Frame:
        """Synthesize and return the next RHEED frame.

        Args:
            timeout_s: Maximum wait duration in seconds (honored when ``realtime=True``;
                must be finite).
            complete_only: Unused by the synthetic backend (all synthetic frames are complete).

        Returns:
            Synthesized ``Frame`` with ``Mono8`` or ``Mono16`` pixel data.

        Raises:
            ValueError: If ``timeout_s`` is non-finite (``NaN`` or ``inf``).
            CameraError: If the camera is not open or not streaming.
            CameraTimeoutError: If ``realtime=True`` and the next frame deadline exceeds
                ``timeout_s``.
        """
        _ = complete_only
        if not math.isfinite(timeout_s):
            raise ValueError(f"timeout_s must be finite, got {timeout_s!r}")
        if not self._is_open:
            raise base.CameraError("Synthetic camera is not open.")
        if not self._is_streaming:
            raise base.CameraError("Synthetic camera is not streaming; call start() first.")

        frame_idx = self._frame_counter
        period_s = 1.0 / self._fps

        if self._realtime:
            now = time.perf_counter()
            if frame_idx > 0 and now < self._next_deadline_s:
                wait_s = self._next_deadline_s - now
                if wait_s > max(0.0, timeout_s):
                    raise base.CameraTimeoutError(
                        f"Next synthetic frame due in {wait_s:.3f}s exceeds timeout "
                        f"{max(0.0, timeout_s):.3f}s"
                    )
                time.sleep(wait_s)
                now = time.perf_counter()
            timestamp_s = now
            if frame_idx == 0 or now - self._next_deadline_s >= period_s:
                self._next_deadline_s = now + period_s
            else:
                self._next_deadline_s += period_s
            elapsed_s = max(0.0, timestamp_s - self._start_time_s)
        else:
            if frame_idx > 0:
                self._sim_elapsed_s += period_s
            elapsed_s = self._sim_elapsed_s
            timestamp_s = self._start_time_s + elapsed_s

        decay_osc = math.exp(-elapsed_s / self._damping_tau_s) if self._damping_tau_s > 0 else 1.0
        decay_base = (
            math.exp(-elapsed_s / self._baseline_decay_tau_s)
            if self._baseline_decay_tau_s > 0
            else 1.0
        )
        osc_phase = math.tau * self._growth_rate_ml_s * elapsed_s + self._oscillation_phase_rad
        osc_term = self._oscillation_amplitude * decay_osc * math.cos(osc_phase)
        spec_mod = max(0.05, 0.85 + 0.15 * decay_base + osc_term)

        exposure_scale = self._exposure_us / _NOMINAL_EXPOSURE_US
        amp_gain = 10.0 ** (self._gain_db / 20.0)  # voltage/amplitude dB gain

        optical_field = exposure_scale * (
            self._static_field + np.float32(0.30 * spec_mod) * self._specular_profile
        )

        is_16bit = self._pixel_format is SyntheticPixelFormat.MONO16
        bit_depth = 16 if is_16bit else 8
        max_val = _MAX_16BIT if is_16bit else _MAX_8BIT

        if self._noise_std > 0:
            if self._enable_shot_noise:
                # Effective full-well photons for Poisson shot noise
                photon_scale = 4000.0 if is_16bit else 200.0
                expected_photons = np.clip(optical_field, 0, 2.0) * photon_scale
                noisy_optical = self._rng.poisson(expected_photons).astype(np.float32) / np.float32(
                    photon_scale
                )
            else:
                noisy_optical = optical_field
            scaled = noisy_optical * np.float32(amp_gain * max_val)
            readout_sigma = self._noise_std * (max_val / _MAX_8BIT)
            readout = self._rng.normal(0.0, readout_sigma, size=(self._height, self._width))
            scaled = scaled + readout.astype(np.float32)
        else:
            scaled = optical_field * np.float32(amp_gain * max_val)

        if is_16bit:
            data: npt.NDArray[np.uint8 | np.uint16] = np.clip(
                np.rint(scaled), 0, _MAX_16BIT
            ).astype(np.uint16)
        else:
            data = np.clip(np.rint(scaled), 0, _MAX_8BIT).astype(np.uint8)

        self._frame_counter += 1
        self._fps_tracker.tick(timestamp_s)

        return models.Frame(
            data=data,
            timestamp_s=timestamp_s,
            frame_id=self._frame_counter,
            bit_depth=bit_depth,
            hardware_timestamp_ns=round(elapsed_s * 1_000_000_000.0),
            pixel_format=self._pixel_format,
            source_id=self._info.camera_id,
        )

    def list_parameters(self) -> list[models.CameraParameter]:
        """List configurable and read-only virtual RHEED parameters.

        Returns:
            List of ``CameraParameter`` descriptors (empty in core backend).

        Raises:
            CameraError: If the camera is not open.
        """
        self._require_open()
        return []

    def get_parameter(self, name: str) -> base.CameraParameterValue:
        """Return the current value of a synthetic camera parameter.

        Args:
            name: Parameter name.

        Returns:
            Current parameter value.

        Raises:
            CameraError: If the camera is not open.
            CameraParameterError: If ``name`` is not supported.
        """
        self._require_open()
        raise base.CameraParameterError(f"Unknown synthetic camera parameter '{name}'.")

    def set_parameter(self, name: str, value: base.CameraParameterValue) -> None:
        """Update a writable synthetic RHEED camera parameter.

        Args:
            name: Writable parameter name.
            value: New value for the parameter.

        Raises:
            CameraError: If the camera is not open.
            CameraParameterError: If ``name`` is not supported.
        """
        self._require_open()
        _ = value
        raise base.CameraParameterError(f"Unknown synthetic camera parameter '{name}'.")

    def execute_command(self, name: str) -> None:
        """Execute a supported virtual camera command.

        Args:
            name: Command name.

        Raises:
            CameraError: If the camera is not open.
            CameraParameterError: If ``name`` is not a supported command.
        """
        self._require_open()
        raise base.CameraParameterError(f"Unknown synthetic camera command '{name}'.")
