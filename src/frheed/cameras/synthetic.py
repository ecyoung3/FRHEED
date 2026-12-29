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

# Minimum valid synthetic sensor dimension in pixels (ensures room for streaks & shadow edge).
_MIN_SENSOR_DIM_PX: int = 16

# Default fractional vertical positions of the shadow edge and specular spot on the sensor.
_DEFAULT_SHADOW_EDGE_FRAC: float = 0.78
_DEFAULT_SPECULAR_Y_FRAC: float = 0.35

# Spatial template geometry and relative intensity weights (normalized to [0, 1] full scale).
_SHADOW_EDGE_MIN_SIGMA_PX: float = 2.0
_SHADOW_EDGE_HEIGHT_FRAC: float = 0.025
_SIGMOID_EXP_CLIP: float = 40.0  # avoids float32 exp() overflow in logistic shadow mask
_HALO_OFFSET_Y_FRAC: float = 0.18
_HALO_MIN_SIGMA_PX: float = 20.0
_HALO_SX_WIDTH_FRAC: float = 0.32
_HALO_SY_HEIGHT_FRAC: float = 0.28
_HALO_AMPLITUDE: float = 0.16
# Convex blend placing streak vertical center 60% toward shadow_edge_y from specular y.
_STREAK_CENTER_SHADOW_FRAC: float = 0.60
_STREAK_MIN_SY_PX: float = 12.0
_STREAK_SY_SHADOW_FRAC: float = 0.26
_MIN_STREAK_SPACING_PX: float = 8.0
_DEFAULT_STREAK_SPACING_PX: float = 80.0
_INT_STREAK_MIN_SIGMA_PX: float = 1.8
_INT_STREAK_MAX_SIGMA_PX: float = 6.0
_INT_STREAK_SPACING_FRAC: float = 0.055
_STREAK_CLIP_SIGMAS: float = 4.0  # skip streaks whose centers lie > 4 sigma outside sensor
_INT_STREAK_AMPLITUDE: float = 0.30
_INT_STREAK_ORDER_DECAY: float = 0.68  # monotonic intensity falloff at higher diffraction orders
_FRAC_STREAK_MIN_SIGMA_PX: float = 1.3
_FRAC_STREAK_SIGMA_SCALE: float = 0.75
_FRAC_STREAK_AMPLITUDE: float = 0.10
_FRAC_STREAK_ORDER_DECAY: float = 0.72
_DARK_FLOOR_OFFSET: float = 0.025
_SPECULAR_MIN_SX_PX: float = 2.5
_SPECULAR_MAX_SX_PX: float = 10.0
_SPECULAR_SX_SPACING_FRAC: float = 0.08
_SPECULAR_MIN_SY_PX: float = 3.0
_SPECULAR_SY_HEIGHT_FRAC: float = 0.035

# Specular oscillation modulation and sensor gain/noise scaling constants.
_SPEC_MOD_MIN: float = 0.05
_SPEC_MOD_STATIC_BASE: float = 0.85
_SPEC_MOD_DECAY_WEIGHT: float = 0.15
_SPEC_SPOT_WEIGHT: float = 0.30
_NOMINAL_EXPOSURE_US: float = 10_000.0  # unity gain reference exposure (10 ms)
_DB_AMPLITUDE_DIVISOR: float = 20.0  # voltage/amplitude dB: linear_gain = 10^(dB / 20)
_MAX_8BIT: float = 255.0
_MAX_16BIT: float = 65535.0
_SHOT_NOISE_PHOTONS_8BIT: float = 200.0  # effective full-well photons for 8-bit shot noise
_SHOT_NOISE_PHOTONS_16BIT: float = 4000.0  # effective full-well photons for 16-bit shot noise
_SHOT_NOISE_FIELD_MAX: float = 2.0
_NS_PER_SECOND: float = 1_000_000_000.0

# Valid parameter bounds shared across __init__, list_parameters, and set_parameter.
_EXPOSURE_BOUNDS_US: tuple[float, float] = (10.0, 1_000_000.0)
_GAIN_BOUNDS_DB: tuple[float, float] = (0.0, 48.0)
_FPS_BOUNDS_HZ: tuple[float, float] = (0.1, 500.0)
_GROWTH_RATE_BOUNDS_ML_S: tuple[float, float] = (0.0, 20.0)
_DAMPING_TAU_BOUNDS_S: tuple[float, float] = (0.1, 10_000.0)
_RECON_ORDER_BOUNDS: tuple[int, int] = (1, 8)
_NOISE_STD_BOUNDS_DN: tuple[float, float] = (0.0, 100.0)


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

        validated_fps = _check_init_float("fps", fps, *_FPS_BOUNDS_HZ)
        validated_growth = _check_init_float(
            "growth_rate_ml_s", growth_rate_ml_s, *_GROWTH_RATE_BOUNDS_ML_S
        )
        validated_damping = _check_init_float(
            "damping_tau_s", damping_tau_s, *_DAMPING_TAU_BOUNDS_S
        )
        validated_baseline_tau = _check_init_float(
            "baseline_decay_tau_s", baseline_decay_tau_s, 0.0, _DAMPING_TAU_BOUNDS_S[1]
        )
        validated_osc_amp = _check_init_float(
            "oscillation_amplitude", oscillation_amplitude, 0.0, 1.0
        )
        if isinstance(oscillation_phase_rad, bool) or not math.isfinite(oscillation_phase_rad):
            raise ValueError(f"oscillation_phase_rad must be finite, got {oscillation_phase_rad!r}")
        resolved_spacing = (
            min(_DEFAULT_STREAK_SPACING_PX, float(width))
            if streak_spacing_px is None
            else streak_spacing_px
        )
        validated_spacing = _check_init_float(
            "streak_spacing_px", resolved_spacing, _MIN_STREAK_SPACING_PX, float(width)
        )
        lo_ord, hi_ord = _RECON_ORDER_BOUNDS
        if (
            isinstance(reconstruction_order, bool)
            or not isinstance(reconstruction_order, int)
            or reconstruction_order < lo_ord
            or reconstruction_order > hi_ord
        ):
            raise ValueError(
                f"reconstruction_order must be int in [{lo_ord}, {hi_ord}], "
                f"got {reconstruction_order!r}"
            )
        validated_exposure = _check_init_float("exposure_us", exposure_us, *_EXPOSURE_BOUNDS_US)
        validated_gain = _check_init_float("gain_db", gain_db, *_GAIN_BOUNDS_DB)
        validated_noise = _check_init_float("noise_std", noise_std, *_NOISE_STD_BOUNDS_DN)

        resolved_shadow_y = (
            _DEFAULT_SHADOW_EDGE_FRAC * height if shadow_edge_y is None else shadow_edge_y
        )
        if isinstance(resolved_shadow_y, bool) or not math.isfinite(resolved_shadow_y):
            raise ValueError(f"shadow_edge_y must be finite, got {shadow_edge_y!r}")

        resolved_spec_pos = (
            (width / 2.0, _DEFAULT_SPECULAR_Y_FRAC * height)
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

        edge_sigma = max(_SHADOW_EDGE_MIN_SIGMA_PX, _SHADOW_EDGE_HEIGHT_FRAC * h)
        shadow_arg = np.clip(
            (y_f - self._shadow_edge_y) / edge_sigma, -_SIGMOID_EXP_CLIP, _SIGMOID_EXP_CLIP
        )
        shadow_mask = (1.0 / (1.0 + np.exp(shadow_arg))).astype(np.float32)

        halo_y = max(0.0, self._shadow_edge_y - _HALO_OFFSET_Y_FRAC * h)
        halo_sx = max(_HALO_MIN_SIGMA_PX, _HALO_SX_WIDTH_FRAC * w)
        halo_sy = max(_HALO_MIN_SIGMA_PX, _HALO_SY_HEIGHT_FRAC * h)
        halo = _HALO_AMPLITUDE * np.exp(
            -0.5 * (((x_f - spec_x) / halo_sx) ** 2 + ((y_f - halo_y) / halo_sy) ** 2)
        )

        streak_center_y = (
            _STREAK_CENTER_SHADOW_FRAC * self._shadow_edge_y
            + (1.0 - _STREAK_CENTER_SHADOW_FRAC) * spec_y
        )
        streak_sy = max(_STREAK_MIN_SY_PX, _STREAK_SY_SHADOW_FRAC * self._shadow_edge_y)
        vertical_env = np.exp(-0.5 * ((y_f - streak_center_y) / streak_sy) ** 2)

        spacing = max(_MIN_STREAK_SPACING_PX, self._streak_spacing_px)
        int_sigma_x = max(
            _INT_STREAK_MIN_SIGMA_PX,
            min(_INT_STREAK_MAX_SIGMA_PX, _INT_STREAK_SPACING_FRAC * spacing),
        )
        streaks = np.zeros((h, w), dtype=np.float32)
        max_order = max(1, math.ceil(max(spec_x, w - spec_x) / spacing))
        for k in range(-max_order, max_order + 1):
            xk = spec_x + k * spacing
            if (
                xk < -_STREAK_CLIP_SIGMAS * int_sigma_x
                or xk > w + _STREAK_CLIP_SIGMAS * int_sigma_x
            ):
                continue
            amp = _INT_STREAK_AMPLITUDE * (_INT_STREAK_ORDER_DECAY ** abs(k))
            profile_x = np.exp(-0.5 * ((x_f - xk) / int_sigma_x) ** 2)
            streaks += (amp * profile_x * vertical_env).astype(np.float32)

        order = max(1, self._reconstruction_order)
        if order > 1:
            frac_sigma_x = max(_FRAC_STREAK_MIN_SIGMA_PX, _FRAC_STREAK_SIGMA_SCALE * int_sigma_x)
            for k in range(-max_order, max_order):
                for m in range(1, order):
                    xf = spec_x + (k + m / order) * spacing
                    if (
                        xf < -_STREAK_CLIP_SIGMAS * frac_sigma_x
                        or xf > w + _STREAK_CLIP_SIGMAS * frac_sigma_x
                    ):
                        continue
                    dist_orders = abs(k + m / order)
                    amp = _FRAC_STREAK_AMPLITUDE * (_FRAC_STREAK_ORDER_DECAY**dist_orders)
                    profile_x = np.exp(-0.5 * ((x_f - xf) / frac_sigma_x) ** 2)
                    streaks += (amp * profile_x * vertical_env).astype(np.float32)

        dark_offset = np.float32(_DARK_FLOOR_OFFSET)
        self._static_field = (dark_offset + (halo + streaks) * shadow_mask).astype(np.float32)

        spec_sx = max(
            _SPECULAR_MIN_SX_PX, min(_SPECULAR_MAX_SX_PX, _SPECULAR_SX_SPACING_FRAC * spacing)
        )
        spec_sy = max(_SPECULAR_MIN_SY_PX, _SPECULAR_SY_HEIGHT_FRAC * h)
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
        spec_mod = max(
            _SPEC_MOD_MIN, _SPEC_MOD_STATIC_BASE + _SPEC_MOD_DECAY_WEIGHT * decay_base + osc_term
        )

        exposure_scale = self._exposure_us / _NOMINAL_EXPOSURE_US
        amp_gain = 10.0 ** (self._gain_db / _DB_AMPLITUDE_DIVISOR)

        optical_field = exposure_scale * (
            self._static_field + np.float32(_SPEC_SPOT_WEIGHT * spec_mod) * self._specular_profile
        )

        is_16bit = self._pixel_format is SyntheticPixelFormat.MONO16
        bit_depth = 16 if is_16bit else 8
        max_val = _MAX_16BIT if is_16bit else _MAX_8BIT

        if self._noise_std > 0:
            if self._enable_shot_noise:
                photon_scale = _SHOT_NOISE_PHOTONS_16BIT if is_16bit else _SHOT_NOISE_PHOTONS_8BIT
                expected_photons = np.clip(optical_field, 0, _SHOT_NOISE_FIELD_MAX) * photon_scale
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
            hardware_timestamp_ns=round(elapsed_s * _NS_PER_SECOND),
            pixel_format=self._pixel_format,
            source_id=self._info.camera_id,
        )

    def list_parameters(self) -> list[models.CameraParameter]:
        """List all configurable and read-only virtual RHEED parameters.

        Returns:
            List of ``CameraParameter`` descriptors.

        Raises:
            CameraError: If the camera is not open.
        """
        self._require_open()
        return [
            models.CameraParameter(
                name="ExposureTime",
                value_type=base.CameraParameterType.FLOAT,
                access=models.CameraAccessMode.READ_WRITE,
                value=self._exposure_us,
                display_name="Exposure Time",
                description="Simulated sensor integration time.",
                unit="us",
                min_value=_EXPOSURE_BOUNDS_US[0],
                max_value=_EXPOSURE_BOUNDS_US[1],
            ),
            models.CameraParameter(
                name="Gain",
                value_type=base.CameraParameterType.FLOAT,
                access=models.CameraAccessMode.READ_WRITE,
                value=self._gain_db,
                display_name="Gain",
                description="Simulated amplifier gain.",
                unit="dB",
                min_value=_GAIN_BOUNDS_DB[0],
                max_value=_GAIN_BOUNDS_DB[1],
            ),
            models.CameraParameter(
                name="AcquisitionFrameRate",
                value_type=base.CameraParameterType.FLOAT,
                access=models.CameraAccessMode.READ_WRITE,
                value=self._fps,
                display_name="Frame Rate",
                description="Simulated frame acquisition rate.",
                unit="Hz",
                min_value=_FPS_BOUNDS_HZ[0],
                max_value=_FPS_BOUNDS_HZ[1],
            ),
            models.CameraParameter(
                name="GrowthRateMLPerSec",
                value_type=base.CameraParameterType.FLOAT,
                access=models.CameraAccessMode.READ_WRITE,
                value=self._growth_rate_ml_s,
                display_name="Growth Rate",
                description="Specular spot oscillation frequency in monolayers per second.",
                unit="ML/s",
                min_value=_GROWTH_RATE_BOUNDS_ML_S[0],
                max_value=_GROWTH_RATE_BOUNDS_ML_S[1],
            ),
            models.CameraParameter(
                name="DampingTauSec",
                value_type=base.CameraParameterType.FLOAT,
                access=models.CameraAccessMode.READ_WRITE,
                value=self._damping_tau_s,
                display_name="Damping Time Constant",
                description="Exponential oscillation damping constant.",
                unit="s",
                min_value=_DAMPING_TAU_BOUNDS_S[0],
                max_value=_DAMPING_TAU_BOUNDS_S[1],
            ),
            models.CameraParameter(
                name="StreakSpacingPx",
                value_type=base.CameraParameterType.FLOAT,
                access=models.CameraAccessMode.READ_WRITE,
                value=self._streak_spacing_px,
                display_name="Streak Spacing",
                description="Horizontal spacing between integer-order RHEED streaks.",
                unit="px",
                min_value=_MIN_STREAK_SPACING_PX,
                max_value=float(self._width),
            ),
            models.CameraParameter(
                name="ReconstructionOrder",
                value_type=base.CameraParameterType.INT,
                access=models.CameraAccessMode.READ_WRITE,
                value=self._reconstruction_order,
                display_name="Reconstruction Order",
                description="Fractional surface reconstruction order (1=1x, 2=2x, 4=4x).",
                min_value=_RECON_ORDER_BOUNDS[0],
                max_value=_RECON_ORDER_BOUNDS[1],
            ),
            models.CameraParameter(
                name="NoiseStd",
                value_type=base.CameraParameterType.FLOAT,
                access=models.CameraAccessMode.READ_WRITE,
                value=self._noise_std,
                display_name="Readout Noise Std",
                description="Gaussian readout noise standard deviation (8-bit ADU equivalent).",
                unit="ADU",
                min_value=_NOISE_STD_BOUNDS_DN[0],
                max_value=_NOISE_STD_BOUNDS_DN[1],
            ),
            models.CameraParameter(
                name="PixelFormat",
                value_type=base.CameraParameterType.ENUM,
                access=models.CameraAccessMode.READ_WRITE,
                value=self._pixel_format,
                display_name="Pixel Format",
                description="Monochrome output bit depth.",
                choices=tuple(fmt.value for fmt in SyntheticPixelFormat),
            ),
            models.CameraParameter(
                name="Width",
                value_type=base.CameraParameterType.INT,
                access=models.CameraAccessMode.READ_ONLY,
                value=self._width,
                display_name="Frame Width",
                description="Sensor width in pixels.",
            ),
            models.CameraParameter(
                name="Height",
                value_type=base.CameraParameterType.INT,
                access=models.CameraAccessMode.READ_ONLY,
                value=self._height,
                display_name="Frame Height",
                description="Sensor height in pixels.",
            ),
            models.CameraParameter(
                name="ResetPhase",
                value_type=base.CameraParameterType.COMMAND,
                access=models.CameraAccessMode.WRITE_ONLY,
                value=None,
                display_name="Reset Oscillation Phase",
                description="Reset simulated growth clock and RNG to t=0.",
            ),
        ]

    def get_parameter(self, name: str) -> base.CameraParameterValue:
        """Return the current value of a synthetic camera parameter.

        Args:
            name: Parameter name.

        Returns:
            Current parameter value.

        Raises:
            CameraError: If the camera is not open.
            CameraParameterError: If ``name`` is a command or unknown parameter.
        """
        self._require_open()
        values: dict[str, base.CameraParameterValue] = {
            "ExposureTime": self._exposure_us,
            "Gain": self._gain_db,
            "AcquisitionFrameRate": self._fps,
            "GrowthRateMLPerSec": self._growth_rate_ml_s,
            "DampingTauSec": self._damping_tau_s,
            "StreakSpacingPx": self._streak_spacing_px,
            "ReconstructionOrder": self._reconstruction_order,
            "NoiseStd": self._noise_std,
            "PixelFormat": self._pixel_format,
            "Width": self._width,
            "Height": self._height,
        }
        if name == "ResetPhase":
            raise base.CameraParameterError(
                "'ResetPhase' is a command; call execute_command('ResetPhase') instead."
            )
        if name not in values:
            raise base.CameraParameterError(f"Unknown synthetic camera parameter '{name}'.")
        return values[name]

    def _validate_float(self, name: str, value: object, lo: float, hi: float) -> float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise base.CameraParameterError(
                f"Parameter '{name}' requires float/int, got {type(value).__name__}"
            )
        fval = float(value)
        if not math.isfinite(fval) or fval < lo or fval > hi:
            raise base.CameraParameterError(
                f"Parameter '{name}' value {fval} out of range [{lo}, {hi}]."
            )
        return fval

    def set_parameter(self, name: str, value: base.CameraParameterValue) -> None:
        """Update a writable synthetic RHEED camera parameter.

        Args:
            name: Writable parameter name.
            value: New value within the parameter's valid bounds.

        Raises:
            CameraError: If the camera is not open.
            CameraParameterError: If ``name`` is unknown, read-only, a command, or
                ``value`` is out of range / wrong type.
        """
        self._require_open()
        match name:
            case "ExposureTime":
                self._exposure_us = self._validate_float(name, value, *_EXPOSURE_BOUNDS_US)
            case "Gain":
                self._gain_db = self._validate_float(name, value, *_GAIN_BOUNDS_DB)
            case "AcquisitionFrameRate":
                self._fps = self._validate_float(name, value, *_FPS_BOUNDS_HZ)
            case "GrowthRateMLPerSec":
                self._growth_rate_ml_s = self._validate_float(
                    name, value, *_GROWTH_RATE_BOUNDS_ML_S
                )
            case "DampingTauSec":
                self._damping_tau_s = self._validate_float(name, value, *_DAMPING_TAU_BOUNDS_S)
            case "StreakSpacingPx":
                self._streak_spacing_px = self._validate_float(
                    name, value, _MIN_STREAK_SPACING_PX, self._width
                )
                self._rebuild_spatial_templates()
            case "ReconstructionOrder":
                if isinstance(value, bool) or not isinstance(value, int):
                    raise base.CameraParameterError(
                        f"Parameter '{name}' requires int, got {type(value).__name__}"
                    )
                lo_ord, hi_ord = _RECON_ORDER_BOUNDS
                if value < lo_ord or value > hi_ord:
                    raise base.CameraParameterError(
                        f"Parameter '{name}' value {value} out of range [{lo_ord}, {hi_ord}]."
                    )
                self._reconstruction_order = value
                self._rebuild_spatial_templates()
            case "NoiseStd":
                self._noise_std = self._validate_float(name, value, *_NOISE_STD_BOUNDS_DN)
            case "PixelFormat":
                if not isinstance(value, str):
                    raise base.CameraParameterError(
                        f"Parameter 'PixelFormat' must be 'Mono8' or 'Mono16', got {value!r}."
                    )
                try:
                    self._pixel_format = SyntheticPixelFormat(value)
                except ValueError as exc:
                    raise base.CameraParameterError(
                        f"Parameter 'PixelFormat' must be 'Mono8' or 'Mono16', got {value!r}."
                    ) from exc
            case "Width" | "Height":
                raise base.CameraParameterError(f"Parameter '{name}' is read-only.")
            case "ResetPhase":
                raise base.CameraParameterError(
                    "'ResetPhase' is a command; call execute_command('ResetPhase') instead."
                )
            case _:
                raise base.CameraParameterError(f"Unknown synthetic camera parameter '{name}'.")

    def execute_command(self, name: str) -> None:
        """Execute a supported virtual camera command.

        Args:
            name: Command name (e.g. ``"ResetPhase"``).

        Raises:
            CameraError: If the camera is not open.
            CameraParameterError: If ``name`` is not a supported command.
        """
        self._require_open()
        if name == "ResetPhase":
            self._reset_simulation_clock()
            return
        raise base.CameraParameterError(f"Unknown synthetic camera command '{name}'.")
