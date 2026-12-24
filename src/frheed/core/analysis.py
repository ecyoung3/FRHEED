"""RHEED signal processing: spectral growth-rate analysis and streak peak fitting.

Implements detrended windowed FFT and Lomb-Scargle periodograms, scale-invariant MAD
peak detection with log-parabolic frequency refinement, nonlinear damped-sinusoid
fitting, and sub-pixel Gaussian diffraction-streak localization.
"""

import dataclasses
import math
from typing import Literal, Self

import numpy as np
import numpy.typing as npt
from scipy import ndimage, optimize, signal

from frheed.core import models

# Scale factor converting Median Absolute Deviation (MAD) to standard deviation sigma for
# normally distributed noise: 1 / Phi^{-1}(3/4) ~= 1.4826022.
_MAD_TO_SIGMA: float = 1.4826

# Ratio FWHM / sigma = 2 * sqrt(2 * ln(2)) ~= 2.3548200 for a Gaussian exp(-x^2 / (2*sigma^2)).
_FWHM_TO_SIGMA: float = 2.0 * math.sqrt(2.0 * math.log(2.0))

# Minimum number of samples required for spectral analysis and 7-parameter damped-sinusoid fitting.
_MIN_SPECTRAL_SAMPLES: int = 8

# Minimum number of samples required to locate and fit 1D diffraction streak peaks.
_MIN_STREAK_SAMPLES: int = 5

# Strictly positive lower frequency floor (Hz) for scipy.signal.lombscargle, which requires
# angular frequency omega > 0 (omega == 0 causes division by zero). 1e-6 Hz corresponds to a
# ~11.6-day period, orders of magnitude below any MBE growth-rate frequency.
_LOMB_SCARGLE_MIN_FREQ_HZ: float = 1e-6

# Minimum number of frequency bins evaluated by the Lomb-Scargle periodogram grid.
_LOMB_SCARGLE_MIN_BINS: int = 64

# Rayleigh resolution guideline: fewer than 3 oscillation cycles limits FFT peak accuracy.
_MIN_CYCLES_WARNING: float = 3.0

# Warn when dominant frequency exceeds 80% of Nyquist (0.4 * f_s), near aliasing roll-off.
_NYQUIST_WARNING_FS_FRACTION: float = 0.4

# Diffuse-halo background filter parameters for find_streak_peaks:
# - Span >= 3x min_distance_px so the filter samples inter-streak valleys rather than peaks.
# - Floor at 15 bins so the low-percentile envelope stays smooth on closely spaced streaks.
# - Use the 20th percentile to reject narrow bright streaks and single-pixel dark noise spikes.
_BG_WINDOW_SPACING_MULT: int = 3
_BG_WINDOW_MIN_BINS: int = 15
_BG_PERCENTILE: float = 20.0

# Secondary prominence floor (2% of residual dynamic range) to suppress tiny noise ripples
# on nearly noiseless synthetic or heavily averaged profiles.
_MIN_PROMINENCE_RANGE_FRACTION: float = 0.02

# Local Gaussian refinement window parameters for find_streak_peaks:
# - _MIN_PEAK_WIDTH_BINS: prevent degenerate zero-width initialization on 1-px sharp streaks.
# - _FIT_WINDOW_FWHM_MULT: half-window of 2.5 * FWHM (~5.9 sigma) captures >99.9% of peak area
#   plus flat baseline wings.
# - _FIT_WINDOW_MIN_HALF_BINS: ensures >= 2*4 + 1 = 9 points for the 4-parameter Gaussian fit.
_MIN_PEAK_WIDTH_BINS: float = 1.5
_FIT_WINDOW_FWHM_MULT: float = 2.5
_FIT_WINDOW_MIN_HALF_BINS: int = 4

# Strictly positive initial amplitude floor so scipy.optimize.curve_fit's p0 stays strictly
# inside its [0, inf) amplitude lower bound.
_MIN_POSITIVE_AMPLITUDE: float = 1e-9

# Minimum positive initial frequency/amplitude scale factor relative to signal standard deviation.
_MIN_AMP_STD_FRACTION: float = 1e-6


@dataclasses.dataclass(frozen=True, slots=True)
class DampedSinusoidFit:
    """Nonlinear fit of a RHEED oscillation to an exponentially damped sinusoid.

    Model evaluated at ``dt = t - t0_s``:

        I(t) = offset + bg_amplitude * exp(-dt / bg_tau_s)
               + osc_amplitude * exp(-dt / osc_tau_s) * cos(2 * pi * frequency_hz * dt + phase_rad)

    Attributes:
        offset: Asymptotic constant intensity offset (ADU).
        bg_amplitude: Initial amplitude of the slow exponential background drift (ADU).
        bg_tau_s: Exponential background decay time constant in seconds.
        osc_amplitude: Initial oscillation amplitude in ADU (``>= 0``).
        osc_tau_s: Oscillation damping time constant in seconds.
        frequency_hz: Fitted RHEED oscillation frequency in Hz (ML/s).
        phase_rad: Wrapped initial oscillation phase in radians within ``[-pi, pi)``.
        frequency_uncertainty_hz: 1-sigma fit uncertainty on ``frequency_hz`` in Hz (or ``np.nan``).
        r_squared: Coefficient of determination ``R^2`` of the fit.
        t0_s: Reference start timestamp ``t[0]`` in seconds.
    """

    offset: float
    bg_amplitude: float
    bg_tau_s: float
    osc_amplitude: float
    osc_tau_s: float
    frequency_hz: float
    phase_rad: float
    frequency_uncertainty_hz: float
    r_squared: float
    t0_s: float

    def evaluate(self, t: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Evaluate the fitted model at timestamps ``t``.

        Args:
            t: Timestamps in seconds (same timebase as ``t0_s``).

        Returns:
            Model intensities as a ``float64`` NumPy array.
        """
        t_arr = np.asarray(t, dtype=np.float64)
        dt = t_arr - self.t0_s
        result: npt.NDArray[np.float64] = (
            self.offset
            + self.bg_amplitude * np.exp(-dt / self.bg_tau_s)
            + self.osc_amplitude
            * np.exp(-dt / self.osc_tau_s)
            * np.cos(2.0 * np.pi * self.frequency_hz * dt + self.phase_rad)
        )
        return result


@dataclasses.dataclass(frozen=True, slots=True)
class StreakPeak:
    """Sub-pixel Gaussian-refined diffraction streak peak.

    Attributes:
        center_px: Refined peak center position along the line profile in pixels.
        center_uncertainty_px: 1-sigma uncertainty on ``center_px`` in pixels.
        fwhm_px: Full width at half maximum of the streak in pixels.
        amplitude: Peak height above local baseline (ADU).
        baseline: Fitted local diffuse background baseline (ADU).
    """

    center_px: float
    center_uncertainty_px: float
    fwhm_px: float
    amplitude: float
    baseline: float


@dataclasses.dataclass(frozen=True, slots=True)
class StreakPeakResult:
    """Collection of detected diffraction streaks and adjacent inter-streak spacings.

    Attributes:
        peaks: Detected ``StreakPeak`` instances sorted by ascending ``center_px``.
        centers_px: Tuple of refined streak centers in pixels.
        fwhms_px: Tuple of streak FWHMs in pixels.
        spacings_px: Tuple of adjacent center-to-center spacings in pixels.
        mean_spacing_px: Mean adjacent streak spacing in pixels, or ``None`` if fewer than 2 peaks.
        spacing_std_px: Standard deviation of adjacent spacings in pixels, or ``None``.
    """

    peaks: tuple[StreakPeak, ...]
    centers_px: tuple[float, ...]
    fwhms_px: tuple[float, ...]
    spacings_px: tuple[float, ...]
    mean_spacing_px: float | None
    spacing_std_px: float | None

    @classmethod
    def empty(cls) -> Self:
        """Return an empty ``StreakPeakResult`` with no detected peaks."""
        return cls(
            peaks=(),
            centers_px=(),
            fwhms_px=(),
            spacings_px=(),
            mean_spacing_px=None,
            spacing_std_px=None,
        )


def _validate_positive_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")


def _validate_nonnegative_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be non-negative and finite, got {value!r}")


def _validate_paired_1d_series(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    *,
    min_samples: int,
    x_name: str = "x",
    y_name: str = "y",
    strictly_increasing: bool = False,
    require_nonzero_variance: bool = False,
    context: str = "analysis",
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Convert and validate paired 1D finite float64 arrays."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError(f"{x_name} and {y_name} must be 1D arrays")
    if x_arr.size != y_arr.size:
        raise ValueError(
            f"{x_name} and {y_name} must have the same length, got {x_arr.size} and {y_arr.size}"
        )
    if x_arr.size < min_samples:
        raise ValueError(
            f"At least {min_samples} samples are required for {context}, got {x_arr.size}"
        )
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError(f"{x_name} and {y_name} must contain only finite values (no NaN or Inf)")
    if strictly_increasing and np.any(np.diff(x_arr) <= 0):
        raise ValueError(f"{x_name} must be strictly increasing")
    if require_nonzero_variance and np.std(y_arr) == 0:
        raise ValueError(f"Cannot run {context} on a constant (zero-variance) signal")
    return x_arr, y_arr


def apply_cutoffs(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    min_val: float | None = None,
    max_val: float | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Filter paired 1D arrays ``(x, y)`` to finite entries within ``[min_val, max_val]``.

    Args:
        x: Independent variable samples (1D).
        y: Dependent variable samples (1D, same length as ``x``).
        min_val: Inclusive lower bound on ``x`` (``None`` for unbounded).
        max_val: Inclusive upper bound on ``x`` (``None`` for unbounded).

    Returns:
        Filtered ``(x_filtered, y_filtered)`` as 1D ``float64`` arrays.

    Raises:
        ValueError: If inputs are not equal-length 1D arrays or a bound is non-finite.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("apply_cutoffs requires 1D arrays")
    if x_arr.size != y_arr.size:
        raise ValueError(
            f"apply_cutoffs requires equal-length arrays, got {x_arr.size} and {y_arr.size}"
        )
    if x_arr.size == 0:
        return (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64))

    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if min_val is not None:
        if not math.isfinite(min_val):
            raise ValueError(f"min_val must be finite or None, got {min_val!r}")
        mask &= x_arr >= min_val
    if max_val is not None:
        if not math.isfinite(max_val):
            raise ValueError(f"max_val must be finite or None, got {max_val!r}")
        mask &= x_arr <= max_val

    return (x_arr[mask].copy(), y_arr[mask].copy())


def check_sampling_uniformity(
    t: npt.ArrayLike,
    *,
    jitter_cv_threshold: float = 0.05,
    drop_gap_factor: float = 1.8,
) -> tuple[bool, float, list[str]]:
    """Inspect timestamp monotonicity, inter-frame jitter CV, and dropped-frame gaps.

    Args:
        t: 1D array of sample timestamps in seconds (length >= 2, all finite).
        jitter_cv_threshold: Maximum acceptable ``std(dt) / mean(dt)`` for uniform FFT.
        drop_gap_factor: Threshold multiple of ``median(dt)`` flagging a dropped frame.

    Returns:
        Tuple ``(is_uniform, jitter_cv, warnings)`` where ``jitter_cv`` is dimensionless.

    Raises:
        ValueError: If ``t`` is not a 1D finite array of length at least 2.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size < 2:
        raise ValueError("check_sampling_uniformity requires a 1D array with at least 2 timestamps")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("Timestamps must contain only finite values (no NaN or Inf)")

    dt = np.diff(t_arr)
    warnings_list: list[str] = []
    is_uniform = True

    if np.any(dt <= 0):
        is_uniform = False
        warnings_list.append("Non-monotonic timestamps detected (dt <= 0).")
        mean_dt = np.mean(dt)
        jitter_cv = float(np.std(dt) / mean_dt) if mean_dt > 0 else np.inf
        return (is_uniform, jitter_cv, warnings_list)

    mean_dt = np.mean(dt)
    jitter_cv = float(np.std(dt) / mean_dt)
    median_dt = np.median(dt)

    if jitter_cv > jitter_cv_threshold:
        is_uniform = False
        warnings_list.append(
            f"High timestamp jitter detected (CV={jitter_cv:.3f} > {jitter_cv_threshold:.2f})."
        )

    drop_count = int(np.sum(dt > drop_gap_factor * median_dt))
    if drop_count > 0:
        is_uniform = False
        warnings_list.append(
            f"Detected {drop_count} dropped-frame gap(s) (> {drop_gap_factor:.1f}x median dt)."
        )

    return (is_uniform, jitter_cv, warnings_list)


def _refine_peak_frequency(
    freqs: npt.NDArray[np.float64],
    power: npt.NDArray[np.float64],
    idx: int,
) -> float:
    """Refine a discrete spectral peak frequency via log-parabolic interpolation."""
    if idx <= 0 or idx >= power.size - 1:
        return float(freqs[idx])

    p_m1 = power[idx - 1]
    p_0 = power[idx]
    p_p1 = power[idx + 1]

    if p_m1 > 0 and p_0 > 0 and p_p1 > 0:
        y_m1 = math.log(p_m1)
        y_0 = math.log(p_0)
        y_p1 = math.log(p_p1)
    else:
        y_m1, y_0, y_p1 = float(p_m1), float(p_0), float(p_p1)

    denom = y_m1 - 2.0 * y_0 + y_p1
    if denom >= 0 or not math.isfinite(denom):
        return float(freqs[idx])

    delta = 0.5 * (y_m1 - y_p1) / denom
    delta = max(-0.5, min(0.5, delta))
    df = 0.5 * (freqs[idx + 1] - freqs[idx - 1])
    return float(freqs[idx] + delta * df)


def detect_spectrum_peaks(
    frequencies_hz: npt.ArrayLike,
    power: npt.ArrayLike,
    *,
    min_freq_hz: float = 0.0,
    max_freq_hz: float | None = None,
    min_peak_separation_hz: float = 0.05,
    snr_threshold: float = 5.0,
    relative_sidelobe_floor: float = 0.01,
) -> list[float]:
    """Detect spectral peaks using a scale-invariant MAD noise floor and sub-bin refinement.

    Peaks are returned sorted from strongest to weakest power.

    Args:
        frequencies_hz: 1D frequency grid in Hz.
        power: 1D spectral power values aligned with ``frequencies_hz``.
        min_freq_hz: Inclusive lower frequency cutoff in Hz.
        max_freq_hz: Optional inclusive upper frequency cutoff in Hz.
        min_peak_separation_hz: Minimum spacing between detected peaks in Hz.
        snr_threshold: Minimum peak height/prominence above the median in multiples of
            the MAD-estimated noise sigma.
        relative_sidelobe_floor: Minimum peak height/prominence as a fraction of the
            maximum spectral power, suppressing windowing sidelobes.

    Returns:
        Refined peak frequencies in Hz, sorted from strongest to weakest spectral power.

    Raises:
        ValueError: If input arrays are mismatched/non-1D or cutoffs are non-finite.
    """
    freqs, pwr = apply_cutoffs(frequencies_hz, power, min_val=min_freq_hz, max_val=max_freq_hz)
    if freqs.size < 3:
        return []

    max_power = np.max(pwr)
    if not np.isfinite(max_power) or max_power <= 0:
        return []

    median_pwr = np.median(pwr)
    mad = np.median(np.abs(pwr - median_pwr))
    sigma_noise = _MAD_TO_SIGMA * mad

    noise_height = median_pwr + snr_threshold * sigma_noise
    sidelobe_floor = relative_sidelobe_floor * max_power
    height_thresh = max(noise_height, sidelobe_floor)
    prom_thresh = max(snr_threshold * sigma_noise, sidelobe_floor)

    df_diffs = np.diff(freqs)
    positive_diffs = df_diffs[df_diffs > 0]
    if positive_diffs.size == 0:
        return []
    df = np.median(positive_diffs)
    distance_bins = max(1, round(min_peak_separation_hz / df))

    peak_indices, _ = signal.find_peaks(
        pwr,
        height=height_thresh,
        prominence=prom_thresh,
        distance=distance_bins,
    )
    if peak_indices.size == 0:
        return []

    # Sort strongest peak first
    order = np.argsort(pwr[peak_indices])[::-1]
    sorted_indices = peak_indices[order]
    return [_refine_peak_frequency(freqs, pwr, int(idx)) for idx in sorted_indices]


def compute_fft_spectrum(
    y_detrended: npt.NDArray[np.float64],
    dt_mean: float,
    *,
    min_freq_hz: float,
    max_freq_hz: float,
    zero_pad_factor: int = 4,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Compute a Hann-windowed, zero-padded single-sided FFT power spectrum.

    Power is coherently normalized by the Hann window sum so a pure cosine
    ``A * cos(2 * pi * f * t)`` yields a peak power near ``A^2``.

    Args:
        y_detrended: 1D detrended intensity time series (uniformly sampled).
        dt_mean: Mean sample spacing ``(t[-1] - t[0]) / (N - 1)`` in seconds (``> 0``).
        min_freq_hz: Inclusive lower frequency bound in Hz (``>= 0``).
        max_freq_hz: Inclusive upper frequency bound in Hz (``> min_freq_hz``).
        zero_pad_factor: Zero-padding multiplier for FFT frequency interpolation (``>= 1``).

    Returns:
        Tuple ``(frequencies_hz, power)`` restricted to ``[min_freq_hz, max_freq_hz]``.

    Raises:
        ValueError: If parameters are out of range.
    """
    _validate_positive_finite(dt_mean, "dt_mean")
    if zero_pad_factor < 1:
        raise ValueError(f"zero_pad_factor must be >= 1, got {zero_pad_factor!r}")

    n = y_detrended.size
    window = np.asarray(signal.windows.hann(n, sym=False), dtype=np.float64)
    y_win = y_detrended * window
    n_fft = n * zero_pad_factor
    freqs_all = np.fft.rfftfreq(n_fft, d=dt_mean)
    fft_vals = np.fft.rfft(y_win, n=n_fft)
    win_sum = np.sum(window)
    power_all = (2.0 * np.abs(fft_vals) / win_sum) ** 2
    band_mask = (freqs_all >= min_freq_hz) & (freqs_all <= max_freq_hz)
    return (
        freqs_all[band_mask].astype(np.float64, copy=True),
        power_all[band_mask].astype(np.float64, copy=True),
    )


def compute_lombscargle_spectrum(
    t_rel: npt.NDArray[np.float64],
    y_detrended: npt.NDArray[np.float64],
    *,
    min_freq_hz: float,
    max_freq_hz: float,
    zero_pad_factor: int = 4,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Compute a normalized Lomb-Scargle periodogram for non-uniform timestamps.

    Args:
        t_rel: Strictly increasing 1D elapsed timestamps starting at 0 in seconds.
        y_detrended: 1D detrended intensity values aligned with ``t_rel``.
        min_freq_hz: Lower frequency bound in Hz (floored at ``_LOMB_SCARGLE_MIN_FREQ_HZ``).
        max_freq_hz: Upper frequency bound in Hz (``> min_freq_hz``).
        zero_pad_factor: Oversampling factor controlling frequency grid spacing (``>= 1``).

    Returns:
        Tuple ``(frequencies_hz, power)`` evaluated across ``[f_start, max_freq_hz]``.

    Raises:
        ValueError: If ``zero_pad_factor < 1`` or ``duration <= 0``.
    """
    if zero_pad_factor < 1:
        raise ValueError(f"zero_pad_factor must be >= 1, got {zero_pad_factor!r}")
    duration = float(t_rel[-1] - t_rel[0])
    _validate_positive_finite(duration, "duration")

    df_target = 1.0 / (duration * zero_pad_factor)
    f_start = max(min_freq_hz, _LOMB_SCARGLE_MIN_FREQ_HZ)
    n_freq = max(_LOMB_SCARGLE_MIN_BINS, math.ceil((max_freq_hz - f_start) / df_target) + 1)
    freqs_band = np.linspace(f_start, max_freq_hz, n_freq, dtype=np.float64)
    angular_freqs = 2.0 * np.pi * freqs_band
    y_centered = y_detrended - np.mean(y_detrended)
    power_band = np.asarray(
        signal.lombscargle(
            t_rel,
            y_centered,
            angular_freqs,
            normalize=True,
        ),
        dtype=np.float64,
    )
    return freqs_band, power_band


def compute_oscillation_spectrum(
    t: npt.ArrayLike,
    intensity: npt.ArrayLike,
    *,
    min_freq_hz: float = 0.05,
    max_freq_hz: float | None = None,
    method: models.SpectrumMethod | Literal["auto", "fft", "lombscargle"] = (
        models.SpectrumMethod.AUTO
    ),
    detrend_order: int = 1,
    zero_pad_factor: int = 4,
    min_peak_separation_hz: float = 0.05,
    snr_threshold: float = 5.0,
) -> models.OscillationResult:
    """Compute a RHEED intensity oscillation spectrum and extract refined growth-rate peaks.

    Pipeline:
    1. Validate finiteness, length >= 8, strictly increasing timestamps, and variance.
    2. Inspect sampling uniformity (jitter CV and dropped-frame gaps).
    3. Detrend drifting background (linear or polynomial against true elapsed time).
    4. Compute either Hann-windowed zero-padded ``rfft`` (uniform timestamps, exact
       ``dt = (t[-1] - t[0]) / (N - 1)``) or normalized ``lombscargle`` (non-uniform).
    5. Detect peaks via scale-invariant MAD threshold and refine with log-parabolic fit.
    6. Emit physical sanity warnings (short cycle count, jitter, dropped frames, Nyquist).

    Args:
        t: Strictly increasing 1D sample timestamps in seconds (length >= 8).
        intensity: 1D intensity values aligned with ``t`` (ADU).
        min_freq_hz: Inclusive lower frequency cutoff in Hz (``>= 0``).
        max_freq_hz: Optional upper frequency cutoff in Hz; clamped to Nyquist if higher.
        method: Spectral estimator (``SpectrumMethod.AUTO``, ``FFT``, or ``LOMB_SCARGLE``).
        detrend_order: Polynomial detrending order (``0`` removes mean, ``1`` removes linear
            drift, ``>= 2`` removes polynomial drift).
        zero_pad_factor: Frequency-grid oversampling / zero-padding factor (``>= 1``).
        min_peak_separation_hz: Minimum separation between detected peaks in Hz (``> 0``).
        snr_threshold: Peak detection threshold in multiples of MAD noise sigma (``> 0``).

    Returns:
        ``OscillationResult`` with frequency grid, power spectrum, refined peaks, and warnings.

    Raises:
        ValueError: If inputs are invalid, non-finite, non-monotonic, too short, or any
            numeric option is outside its valid domain.
    """
    t_arr, y_arr = _validate_paired_1d_series(
        t,
        intensity,
        min_samples=_MIN_SPECTRAL_SAMPLES,
        x_name="t",
        y_name="intensity",
        strictly_increasing=True,
        context="spectral analysis",
    )

    try:
        method_enum = models.SpectrumMethod(method)
    except ValueError as exc:
        raise ValueError(f"method must be 'auto', 'fft', or 'lombscargle', got {method!r}") from exc

    if detrend_order < 0:
        raise ValueError(f"detrend_order must be >= 0, got {detrend_order!r}")
    if zero_pad_factor < 1:
        raise ValueError(f"zero_pad_factor must be >= 1, got {zero_pad_factor!r}")
    _validate_nonnegative_finite(min_freq_hz, "min_freq_hz")
    _validate_positive_finite(min_peak_separation_hz, "min_peak_separation_hz")
    _validate_positive_finite(snr_threshold, "snr_threshold")

    is_uniform, jitter_cv, warnings_list = check_sampling_uniformity(t_arr)
    if method_enum is models.SpectrumMethod.AUTO:
        chosen_method = (
            models.SpectrumMethod.FFT if is_uniform else models.SpectrumMethod.LOMB_SCARGLE
        )
    else:
        chosen_method = method_enum

    n = t_arr.size
    t_rel = t_arr - t_arr[0]
    duration = float(t_rel[-1])
    dt_mean = duration / (n - 1)
    dt_median = float(np.median(np.diff(t_arr)))
    fs = (1.0 / dt_mean) if chosen_method is models.SpectrumMethod.FFT else (1.0 / dt_median)
    nyquist = 0.5 * fs

    if max_freq_hz is not None:
        _validate_positive_finite(max_freq_hz, "max_freq_hz")
        f_max = min(max_freq_hz, nyquist)
    else:
        f_max = nyquist

    if min_freq_hz >= f_max:
        raise ValueError(
            f"min_freq_hz ({min_freq_hz}) must be less than upper frequency bound ({f_max:.4f} Hz)"
        )

    def _empty_spectrum_result(warning_msg: str) -> models.OscillationResult:
        warnings_list.append(warning_msg)
        n_fft = n * zero_pad_factor
        freqs_all = np.fft.rfftfreq(n_fft, d=dt_mean)
        band_mask = (freqs_all >= min_freq_hz) & (freqs_all <= f_max)
        freqs_zero = freqs_all[band_mask]
        return models.OscillationResult(
            frequencies_hz=freqs_zero,
            power=np.zeros_like(freqs_zero),
            peak_frequencies_hz=(),
            dominant_frequency_hz=None,
            method=chosen_method,
            sampling_jitter_cv=jitter_cv,
            warnings=tuple(warnings_list),
        )

    # Constant / zero-variance guard
    if np.std(y_arr) == 0:
        return _empty_spectrum_result(
            "Signal has zero variance (constant intensity); no peaks detected."
        )

    # Detrend against physical elapsed time
    if detrend_order == 0:
        y_det = y_arr - np.mean(y_arr)
    elif detrend_order == 1 and is_uniform:
        y_det = np.asarray(signal.detrend(y_arr, type="linear"), dtype=np.float64)
    else:
        poly_deg = min(detrend_order, n - 1)
        coeffs = np.polyfit(t_rel, y_arr, deg=poly_deg)
        y_det = y_arr - np.polyval(coeffs, t_rel)

    if np.std(y_det) == 0:
        return _empty_spectrum_result(
            "Detrended signal has zero variance; no oscillations detected."
        )

    if chosen_method is models.SpectrumMethod.FFT:
        freqs_band, power_band = compute_fft_spectrum(
            y_det,
            dt_mean,
            min_freq_hz=min_freq_hz,
            max_freq_hz=f_max,
            zero_pad_factor=zero_pad_factor,
        )
    else:
        freqs_band, power_band = compute_lombscargle_spectrum(
            t_rel,
            y_det,
            min_freq_hz=min_freq_hz,
            max_freq_hz=f_max,
            zero_pad_factor=zero_pad_factor,
        )

    peak_freqs = detect_spectrum_peaks(
        freqs_band,
        power_band,
        min_freq_hz=min_freq_hz,
        max_freq_hz=f_max,
        min_peak_separation_hz=min_peak_separation_hz,
        snr_threshold=snr_threshold,
    )
    dominant = peak_freqs[0] if peak_freqs else None

    if dominant is not None:
        cycles = duration * dominant
        if cycles < _MIN_CYCLES_WARNING:
            warnings_list.append(
                f"Short analysis window: only {cycles:.2f} cycles (< 3 cycles) at "
                f"{dominant:.3f} Hz; frequency accuracy is limited."
            )
        if dominant > _NYQUIST_WARNING_FS_FRACTION * fs:
            warnings_list.append(
                f"Dominant frequency {dominant:.3f} Hz approaches Nyquist limit ({nyquist:.3f} Hz)."
            )

    return models.OscillationResult(
        frequencies_hz=freqs_band,
        power=power_band,
        peak_frequencies_hz=tuple(peak_freqs),
        dominant_frequency_hz=dominant,
        method=chosen_method,
        sampling_jitter_cv=jitter_cv,
        warnings=tuple(warnings_list),
    )


def _damped_sinusoid_model(
    dt: npt.NDArray[np.float64],
    offset: float,
    bg_amp: float,
    bg_tau: float,
    osc_amp: float,
    osc_tau: float,
    freq: float,
    phase: float,
) -> npt.NDArray[np.float64]:
    """Parametric 7-parameter RHEED oscillation model passed to ``scipy.optimize.curve_fit``."""
    res: npt.NDArray[np.float64] = (
        offset
        + bg_amp * np.exp(-dt / bg_tau)
        + osc_amp * np.exp(-dt / osc_tau) * np.cos(2.0 * np.pi * freq * dt + phase)
    )
    return res


def _damped_sinusoid_no_bg_model(
    dt: npt.NDArray[np.float64],
    offset: float,
    osc_amp: float,
    osc_tau: float,
    freq: float,
    phase: float,
) -> npt.NDArray[np.float64]:
    """Reduced 5-parameter model used for covariance estimation if background terms degenerate."""
    res: npt.NDArray[np.float64] = offset + osc_amp * np.exp(-dt / osc_tau) * np.cos(
        2.0 * np.pi * freq * dt + phase
    )
    return res


def fit_damped_sinusoid(
    t: npt.ArrayLike,
    intensity: npt.ArrayLike,
    initial_freq_hz: float | None = None,
) -> DampedSinusoidFit:
    """Fit a RHEED oscillation time series to an exponentially damped sinusoid with drift.

    Model (with ``dt = t - t[0]``):

        I(t) = I_0 + B * exp(-dt / tau_b) + A * exp(-dt / tau_d) * cos(2*pi*f*dt + phi)

    Args:
        t: Strictly increasing finite timestamps in seconds (length >= 8).
        intensity: Finite intensity samples (same length as ``t``, non-zero variance).
        initial_freq_hz: Optional starting frequency guess in Hz. If ``None``, estimated
            automatically via ``compute_oscillation_spectrum``.

    Returns:
        ``DampedSinusoidFit`` containing fitted parameters, frequency uncertainty, and ``R^2``.

    Raises:
        ValueError: If inputs are invalid, constant, non-monotonic, too short, or
            ``initial_freq_hz`` is non-positive/non-finite.
    """
    t_arr, y_arr = _validate_paired_1d_series(
        t,
        intensity,
        min_samples=_MIN_SPECTRAL_SAMPLES,
        x_name="t",
        y_name="intensity",
        strictly_increasing=True,
        require_nonzero_variance=True,
        context="damped-sinusoid fit",
    )

    t0 = float(t_arr[0])
    dt = t_arr - t0
    duration = float(dt[-1])
    dt_median = float(np.median(np.diff(t_arr)))
    nyquist = 0.5 / dt_median

    if initial_freq_hz is not None:
        _validate_positive_finite(initial_freq_hz, "initial_freq_hz")
        f0 = initial_freq_hz
    else:
        spec = compute_oscillation_spectrum(t_arr, y_arr)
        if spec.dominant_frequency_hz is not None:
            f0 = spec.dominant_frequency_hz
        elif spec.power.size > 0 and np.max(spec.power) > 0:
            f0 = float(spec.frequencies_hz[int(np.argmax(spec.power))])
        else:
            f0 = max(1.0 / duration, 0.1)

    # Initial linear detrend + harmonic projection for robust A0, phi0
    lin_coeffs = np.polyfit(dt, y_arr, deg=1)
    y_det = y_arr - np.polyval(lin_coeffs, dt)
    omega0 = 2.0 * np.pi * f0
    design = np.column_stack([np.cos(omega0 * dt), np.sin(omega0 * dt)])
    ls_coeffs, *_ = np.linalg.lstsq(design, y_det, rcond=None)
    c_cos, c_sin = ls_coeffs[0], ls_coeffs[1]
    amp0 = max(math.hypot(c_cos, c_sin), _MIN_AMP_STD_FRACTION * float(np.std(y_arr)))
    phi0 = math.atan2(-c_sin, c_cos)

    # Estimate asymptotic offset from the final 20% of samples and initial drift from the first 20%.
    edge_n = max(3, t_arr.size // 5)
    offset0 = float(np.mean(y_arr[-edge_n:]))
    bg_amp0 = float(np.mean(y_arr[:edge_n]) - offset0)
    tau_min = max(1e-3 * duration, _LOMB_SCARGLE_MIN_FREQ_HZ)
    tau_max = max(1e4 * duration, 10.0)
    tau_init = max(0.5 * duration, tau_min * 2.0)

    f_lo = max(_LOMB_SCARGLE_MIN_FREQ_HZ, 0.5 * f0)
    f_hi = min(nyquist, 1.5 * f0)
    if f_lo >= f_hi:
        f_lo = max(_LOMB_SCARGLE_MIN_FREQ_HZ, 0.25 * nyquist)
        f_hi = nyquist

    p0 = [offset0, bg_amp0, tau_init, amp0, tau_init, min(max(f0, f_lo), f_hi), phi0]
    lower = [-np.inf, -np.inf, tau_min, 0, tau_min, f_lo, -2.0 * np.pi]
    upper = [np.inf, np.inf, tau_max, np.inf, tau_max, f_hi, 2.0 * np.pi]

    fit_result = optimize.curve_fit(
        _damped_sinusoid_model,
        dt,
        y_arr,
        p0=p0,
        bounds=(lower, upper),
        method="trf",
        maxfev=15000,
    )
    popt, pcov = fit_result[0], fit_result[1]

    offset_fit, bg_amp_fit, bg_tau_fit, osc_amp_fit, osc_tau_fit, freq_fit, phase_fit = (
        float(v) for v in popt
    )

    # Extract 1-sigma frequency uncertainty; if degenerate bg term made pcov singular,
    # estimate uncertainty from the reduced 5-parameter oscillation model.
    freq_var = float(pcov[5, 5]) if pcov.shape == (7, 7) else np.nan
    if math.isfinite(freq_var) and freq_var >= 0:
        freq_unc = math.sqrt(freq_var)
    else:
        p0_red = [offset_fit, osc_amp_fit, osc_tau_fit, freq_fit, phase_fit]
        lo_red = [-np.inf, 0, tau_min, f_lo, -2.0 * np.pi]
        hi_red = [np.inf, np.inf, tau_max, f_hi, 2.0 * np.pi]
        y_no_bg = y_arr - bg_amp_fit * np.exp(-dt / bg_tau_fit)
        red_result = optimize.curve_fit(
            _damped_sinusoid_no_bg_model,
            dt,
            y_no_bg,
            p0=p0_red,
            bounds=(lo_red, hi_red),
            method="trf",
            maxfev=10000,
        )
        pcov_red = red_result[1]
        red_var = float(pcov_red[3, 3])
        freq_unc = math.sqrt(red_var) if (math.isfinite(red_var) and red_var >= 0) else np.nan

    y_pred = _damped_sinusoid_model(
        dt,
        offset_fit,
        bg_amp_fit,
        bg_tau_fit,
        osc_amp_fit,
        osc_tau_fit,
        freq_fit,
        phase_fit,
    )
    ss_res = np.sum((y_arr - y_pred) ** 2)
    ss_tot = np.sum((y_arr - np.mean(y_arr)) ** 2)
    r_squared = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 1.0

    wrapped_phase = (phase_fit + math.pi) % (2.0 * math.pi) - math.pi

    return DampedSinusoidFit(
        offset=offset_fit,
        bg_amplitude=bg_amp_fit,
        bg_tau_s=bg_tau_fit,
        osc_amplitude=osc_amp_fit,
        osc_tau_s=osc_tau_fit,
        frequency_hz=freq_fit,
        phase_rad=wrapped_phase,
        frequency_uncertainty_hz=freq_unc,
        r_squared=r_squared,
        t0_s=t0,
    )


def _gaussian_with_baseline(
    x: npt.NDArray[np.float64],
    baseline: float,
    amplitude: float,
    center: float,
    sigma: float,
) -> npt.NDArray[np.float64]:
    """Parametric 4-parameter Gaussian-plus-baseline model for ``scipy.optimize.curve_fit``."""
    res: npt.NDArray[np.float64] = baseline + amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return res


def find_streak_peaks(
    positions_px: npt.ArrayLike,
    intensities: npt.ArrayLike,
    min_distance_px: float = 5.0,
    prominence_sigma: float = 4.0,
) -> StreakPeakResult:
    """Locate diffraction streak peaks to sub-pixel precision via local Gaussian fitting.

    Subtracts a smooth diffuse background estimate before discrete peak detection, then
    refines each peak center and FWHM on the local profile segment using nonlinear
    Gaussian fitting.

    Args:
        positions_px: Strictly increasing 1D sample positions along a line profile (pixels).
        intensities: Corresponding 1D intensity values (ADU).
        min_distance_px: Minimum center-to-center spacing between adjacent streaks (pixels).
        prominence_sigma: Minimum peak prominence in multiples of estimated noise sigma.

    Returns:
        ``StreakPeakResult`` with sorted Gaussian-refined peaks, FWHMs, and spacings.

    Raises:
        ValueError: If arrays are invalid, non-monotonic, shorter than 5 samples, or
            parameters are non-positive/non-finite.
    """
    pos, vals = _validate_paired_1d_series(
        positions_px,
        intensities,
        min_samples=_MIN_STREAK_SAMPLES,
        x_name="positions_px",
        y_name="intensities",
        strictly_increasing=True,
        context="streak peak finding",
    )
    _validate_positive_finite(min_distance_px, "min_distance_px")
    _validate_positive_finite(prominence_sigma, "prominence_sigma")

    dx = float(np.median(np.diff(pos)))
    min_dist_bins = max(1, round(min_distance_px / dx))

    # Smooth diffuse background via low-percentile filter wider than individual streaks
    bg_win = min(pos.size, max(min_dist_bins * _BG_WINDOW_SPACING_MULT, _BG_WINDOW_MIN_BINS))
    if bg_win % 2 == 0 and bg_win < pos.size:
        bg_win += 1
    background = np.asarray(
        ndimage.percentile_filter(vals, percentile=_BG_PERCENTILE, size=bg_win, mode="nearest"),
        dtype=np.float64,
    )
    residual = vals - background

    # First-difference MAD noise estimator (insensitive to smooth halos and sparse peaks)
    diffs = np.diff(vals)
    diff_mad = np.median(np.abs(diffs - np.median(diffs)))
    noise_sigma = (_MAD_TO_SIGMA * diff_mad) / math.sqrt(2.0)

    dyn_range = np.max(residual) - np.min(residual)
    if dyn_range <= 0:
        return StreakPeakResult.empty()

    prom_thresh = max(prominence_sigma * noise_sigma, _MIN_PROMINENCE_RANGE_FRACTION * dyn_range)
    raw_indices, _ = signal.find_peaks(residual, distance=min_dist_bins, prominence=prom_thresh)

    if raw_indices.size == 0:
        return StreakPeakResult.empty()

    widths_bins, _, _, _ = signal.peak_widths(residual, raw_indices, rel_height=0.5)

    refined_peaks: list[StreakPeak] = []
    n = pos.size
    for idx_pos, raw_idx in enumerate(raw_indices):
        k = int(raw_idx)
        w_bins = max(float(widths_bins[idx_pos]), _MIN_PEAK_WIDTH_BINS)
        half_win = max(_FIT_WINDOW_MIN_HALF_BINS, round(_FIT_WINDOW_FWHM_MULT * w_bins))

        # Clamp fitting window so it does not overlap adjacent detected peaks
        left_limit = 0
        if idx_pos > 0:
            left_limit = (int(raw_indices[idx_pos - 1]) + k) // 2
        right_limit = n
        if idx_pos + 1 < raw_indices.size:
            right_limit = (k + int(raw_indices[idx_pos + 1])) // 2 + 1

        start = max(left_limit, k - half_win)
        stop = min(right_limit, k + half_win + 1)

        seg_x = pos[start:stop]
        seg_y = vals[start:stop]

        b0 = float(np.min(seg_y))
        a0 = max(float(vals[k] - b0), _MIN_POSITIVE_AMPLITUDE)
        mu0 = float(pos[k])
        sigma0 = max((w_bins * dx) / _FWHM_TO_SIGMA, 0.5 * dx)

        if seg_x.size >= 4:
            lo_mu = max(float(seg_x[0]), mu0 - 2.0 * dx)
            hi_mu = min(float(seg_x[-1]), mu0 + 2.0 * dx)
            sigma_hi = max(float(seg_x[-1] - seg_x[0]), 2.0 * sigma0)
            try:
                gauss_result = optimize.curve_fit(
                    _gaussian_with_baseline,
                    seg_x,
                    seg_y,
                    p0=[b0, a0, mu0, sigma0],
                    bounds=(
                        [-np.inf, 0, lo_mu, 0.1 * dx],
                        [np.inf, np.inf, hi_mu, sigma_hi],
                    ),
                    method="trf",
                    maxfev=5000,
                )
                popt, pcov = gauss_result[0], gauss_result[1]
                base_f, amp_f, mu_f, sigma_f = (float(v) for v in popt)
                mu_var = float(pcov[2, 2])
                mu_unc = math.sqrt(mu_var) if (math.isfinite(mu_var) and mu_var >= 0) else dx
                refined_peaks.append(
                    StreakPeak(
                        center_px=mu_f,
                        center_uncertainty_px=mu_unc,
                        fwhm_px=_FWHM_TO_SIGMA * sigma_f,
                        amplitude=amp_f,
                        baseline=base_f,
                    )
                )
                continue
            except (RuntimeError, ValueError):
                pass

        # Parabolic fallback if Gaussian curve_fit could not converge
        if 0 < k < n - 1:
            y_m1, y_0, y_p1 = vals[k - 1], vals[k], vals[k + 1]
            denom = y_m1 - 2.0 * y_0 + y_p1
            delta = float(0.5 * (y_m1 - y_p1) / denom) if denom < 0 else 0.0
            delta = max(-0.5, min(0.5, delta))
            center_fallback = float(pos[k] + delta * dx)
        else:
            center_fallback = float(pos[k])

        refined_peaks.append(
            StreakPeak(
                center_px=center_fallback,
                center_uncertainty_px=dx,
                fwhm_px=w_bins * dx,
                amplitude=a0,
                baseline=b0,
            )
        )

    refined_peaks.sort(key=lambda p: p.center_px)
    centers = tuple(p.center_px for p in refined_peaks)
    fwhms = tuple(p.fwhm_px for p in refined_peaks)
    if len(centers) >= 2:
        spacings_arr = np.diff(np.asarray(centers, dtype=np.float64))
        spacings = tuple(float(s) for s in spacings_arr)
        mean_spacing: float | None = float(np.mean(spacings_arr))
        spacing_std: float | None = float(np.std(spacings_arr))
    else:
        spacings = ()
        mean_spacing = None
        spacing_std = None

    return StreakPeakResult(
        peaks=tuple(refined_peaks),
        centers_px=centers,
        fwhms_px=fwhms,
        spacings_px=spacings,
        mean_spacing_px=mean_spacing,
        spacing_std_px=spacing_std,
    )
