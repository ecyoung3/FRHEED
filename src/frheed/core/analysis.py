"""Headless RHEED signal processing: spectral growth-rate analysis and streak peak fitting.

Implements detrended windowed FFT and Lomb-Scargle periodograms, scale-invariant MAD
peak detection with log-parabolic frequency refinement, nonlinear damped-sinusoid
fitting, and sub-pixel Gaussian diffraction-streak localization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import ndimage, optimize, signal

from frheed.core.models import OscillationResult

_MAD_TO_SIGMA: float = 1.4826
_FWHM_TO_SIGMA: float = 2.0 * math.sqrt(2.0 * math.log(2.0))


@dataclass(frozen=True, slots=True)
class DampedSinusoidFit:
    """Nonlinear fit of a RHEED oscillation to an exponentially damped sinusoid.

    Model evaluated at ``dt = t - t0_s``:

        I(t) = offset + bg_amplitude * exp(-dt / bg_tau_s)
               + osc_amplitude * exp(-dt / osc_tau_s) * cos(2 * pi * frequency_hz * dt + phase_rad)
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
        """Evaluate the fitted model at timestamps ``t``."""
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


@dataclass(frozen=True, slots=True)
class StreakPeak:
    """Sub-pixel Gaussian-refined diffraction streak peak."""

    center_px: float
    center_uncertainty_px: float
    fwhm_px: float
    amplitude: float
    baseline: float


@dataclass(frozen=True, slots=True)
class StreakPeakResult:
    """Collection of detected diffraction streaks and adjacent inter-streak spacings."""

    peaks: tuple[StreakPeak, ...]
    centers_px: tuple[float, ...]
    fwhms_px: tuple[float, ...]
    spacings_px: tuple[float, ...]
    mean_spacing_px: float | None
    spacing_std_px: float | None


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
        min_val: Inclusive lower bound on ``x`` (None for unbounded).
        max_val: Inclusive upper bound on ``x`` (None for unbounded).

    Returns:
        Filtered ``(x_filtered, y_filtered)`` as 1D ``float64`` arrays.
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
        Tuple ``(is_uniform, jitter_cv, warnings)``.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size < 2:
        raise ValueError("check_sampling_uniformity requires a 1D array with at least 2 timestamps")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("Timestamps must contain only finite values (no NaN or Inf)")

    dt = np.diff(t_arr)
    warnings_list: list[str] = []
    is_uniform = True

    if np.any(dt <= 0.0):
        is_uniform = False
        warnings_list.append("Non-monotonic timestamps detected (dt <= 0).")
        mean_dt = float(np.mean(dt))
        jitter_cv = float(np.std(dt) / mean_dt) if mean_dt > 0.0 else float("inf")
        return (is_uniform, jitter_cv, warnings_list)

    mean_dt = float(np.mean(dt))
    std_dt = float(np.std(dt))
    jitter_cv = float(std_dt / mean_dt)
    median_dt = float(np.median(dt))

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

    p_m1 = float(power[idx - 1])
    p_0 = float(power[idx])
    p_p1 = float(power[idx + 1])

    if p_m1 > 0.0 and p_0 > 0.0 and p_p1 > 0.0:
        y_m1 = math.log(p_m1)
        y_0 = math.log(p_0)
        y_p1 = math.log(p_p1)
    else:
        y_m1, y_0, y_p1 = p_m1, p_0, p_p1

    denom = y_m1 - 2.0 * y_0 + y_p1
    if denom >= 0.0 or not math.isfinite(denom):
        return float(freqs[idx])

    delta = 0.5 * (y_m1 - y_p1) / denom
    delta = max(-0.5, min(0.5, delta))
    df = 0.5 * float(freqs[idx + 1] - freqs[idx - 1])
    return float(freqs[idx]) + delta * df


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
    """
    freqs, pwr = apply_cutoffs(frequencies_hz, power, min_val=min_freq_hz, max_val=max_freq_hz)
    if freqs.size < 3:
        return []

    max_power = float(np.max(pwr))
    if not math.isfinite(max_power) or max_power <= 0.0:
        return []

    median_pwr = float(np.median(pwr))
    mad = float(np.median(np.abs(pwr - median_pwr)))
    sigma_noise = _MAD_TO_SIGMA * mad

    noise_height = median_pwr + snr_threshold * sigma_noise
    sidelobe_floor = relative_sidelobe_floor * max_power
    height_thresh = max(noise_height, sidelobe_floor)
    prom_thresh = max(snr_threshold * sigma_noise, sidelobe_floor)

    df_diffs = np.diff(freqs)
    positive_diffs = df_diffs[df_diffs > 0.0]
    if positive_diffs.size == 0:
        return []
    df = float(np.median(positive_diffs))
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


def compute_oscillation_spectrum(
    t: npt.ArrayLike,
    intensity: npt.ArrayLike,
    *,
    min_freq_hz: float = 0.05,
    max_freq_hz: float | None = None,
    method: str = "auto",
    detrend_order: int = 1,
    zero_pad_factor: int = 4,
    min_peak_separation_hz: float = 0.05,
    snr_threshold: float = 5.0,
) -> OscillationResult:
    """Compute a RHEED intensity oscillation spectrum and extract refined growth-rate peaks.

    Pipeline:
    1. Validate finiteness, length >= 8, strictly increasing timestamps, and variance.
    2. Inspect sampling uniformity (jitter CV and dropped-frame gaps).
    3. Detrend drifting background (linear or polynomial against true elapsed time).
    4. Compute either Hann-windowed zero-padded ``rfft`` (uniform timestamps, exact
       ``dt = (t[-1] - t[0]) / (N - 1)``) or normalized ``lombscargle`` (non-uniform).
    5. Detect peaks via scale-invariant MAD threshold and refine with log-parabolic fit.
    6. Emit physical sanity warnings (short cycle count, jitter, dropped frames, Nyquist).
    """
    t_arr = np.asarray(t, dtype=np.float64)
    y_arr = np.asarray(intensity, dtype=np.float64)

    if t_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("t and intensity must be 1D arrays")
    if t_arr.size != y_arr.size:
        raise ValueError(
            f"t and intensity must have the same length, got {t_arr.size} and {y_arr.size}"
        )
    if t_arr.size < 8:
        raise ValueError(f"At least 8 samples are required for spectral analysis, got {t_arr.size}")
    if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("t and intensity must contain only finite values (no NaN or Inf)")
    if np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("Timestamps t must be strictly increasing")

    if method not in ("auto", "fft", "lombscargle"):
        raise ValueError(f"method must be 'auto', 'fft', or 'lombscargle', got {method!r}")
    if detrend_order < 0:
        raise ValueError(f"detrend_order must be >= 0, got {detrend_order!r}")
    if zero_pad_factor < 1:
        raise ValueError(f"zero_pad_factor must be >= 1, got {zero_pad_factor!r}")
    if min_freq_hz < 0.0 or not math.isfinite(min_freq_hz):
        raise ValueError(f"min_freq_hz must be non-negative and finite, got {min_freq_hz!r}")
    if min_peak_separation_hz <= 0.0 or not math.isfinite(min_peak_separation_hz):
        raise ValueError(
            f"min_peak_separation_hz must be positive and finite, got {min_peak_separation_hz!r}"
        )
    if snr_threshold <= 0.0 or not math.isfinite(snr_threshold):
        raise ValueError(f"snr_threshold must be positive and finite, got {snr_threshold!r}")

    is_uniform, jitter_cv, warnings_list = check_sampling_uniformity(t_arr)
    chosen_method = ("fft" if is_uniform else "lombscargle") if method == "auto" else method

    n = t_arr.size
    t_rel = t_arr - t_arr[0]
    duration = float(t_rel[-1])
    dt_mean = duration / float(n - 1)
    dt_median = float(np.median(np.diff(t_arr)))
    fs = (1.0 / dt_mean) if chosen_method == "fft" else (1.0 / dt_median)
    nyquist = 0.5 * fs

    if max_freq_hz is not None:
        if not math.isfinite(max_freq_hz) or max_freq_hz <= 0.0:
            raise ValueError(f"max_freq_hz must be positive and finite, got {max_freq_hz!r}")
        f_max = min(float(max_freq_hz), nyquist)
    else:
        f_max = nyquist

    if min_freq_hz >= f_max:
        raise ValueError(
            f"min_freq_hz ({min_freq_hz}) must be less than upper frequency bound ({f_max:.4f} Hz)"
        )

    # Constant / zero-variance guard
    if float(np.std(y_arr)) == 0.0:
        warnings_list.append("Signal has zero variance (constant intensity); no peaks detected.")
        n_fft = n * zero_pad_factor
        freqs_all = np.fft.rfftfreq(n_fft, d=dt_mean)
        band_mask = (freqs_all >= min_freq_hz) & (freqs_all <= f_max)
        freqs_band = freqs_all[band_mask]
        return OscillationResult(
            frequencies_hz=freqs_band,
            power=np.zeros_like(freqs_band),
            peak_frequencies_hz=(),
            dominant_frequency_hz=None,
            method=chosen_method,
            sampling_jitter_cv=jitter_cv,
            warnings=tuple(warnings_list),
        )

    # Detrend against physical elapsed time
    if detrend_order == 0:
        y_det = y_arr - float(np.mean(y_arr))
    elif detrend_order == 1 and is_uniform:
        y_det = np.asarray(signal.detrend(y_arr, type="linear"), dtype=np.float64)
    else:
        poly_deg = min(detrend_order, n - 1)
        coeffs = np.polyfit(t_rel, y_arr, deg=poly_deg)
        y_det = y_arr - np.polyval(coeffs, t_rel)

    if float(np.std(y_det)) == 0.0:
        warnings_list.append("Detrended signal has zero variance; no oscillations detected.")
        n_fft = n * zero_pad_factor
        freqs_all = np.fft.rfftfreq(n_fft, d=dt_mean)
        band_mask = (freqs_all >= min_freq_hz) & (freqs_all <= f_max)
        freqs_band = freqs_all[band_mask]
        return OscillationResult(
            frequencies_hz=freqs_band,
            power=np.zeros_like(freqs_band),
            peak_frequencies_hz=(),
            dominant_frequency_hz=None,
            method=chosen_method,
            sampling_jitter_cv=jitter_cv,
            warnings=tuple(warnings_list),
        )

    if chosen_method == "fft":
        window = np.asarray(signal.windows.hann(n, sym=False), dtype=np.float64)
        y_win = y_det * window
        n_fft = n * zero_pad_factor
        freqs_all = np.fft.rfftfreq(n_fft, d=dt_mean)
        fft_vals = np.fft.rfft(y_win, n=n_fft)
        win_sum = float(np.sum(window))
        # Coherent single-sided power normalized so A*cos(2*pi*f*t) has peak ~ A^2
        power_all = (2.0 * np.abs(fft_vals) / win_sum) ** 2
        band_mask = (freqs_all >= min_freq_hz) & (freqs_all <= f_max)
        freqs_band = freqs_all[band_mask].astype(np.float64, copy=True)
        power_band = power_all[band_mask].astype(np.float64, copy=True)
    else:
        df_target = 1.0 / (duration * float(zero_pad_factor))
        f_start = max(min_freq_hz, 1e-6)
        n_freq = max(64, math.ceil((f_max - f_start) / df_target) + 1)
        freqs_band = np.linspace(f_start, f_max, n_freq, dtype=np.float64)
        angular_freqs = 2.0 * np.pi * freqs_band
        y_centered = y_det - float(np.mean(y_det))
        power_band = np.asarray(
            signal.lombscargle(
                t_rel,
                y_centered,
                angular_freqs,
                normalize=True,
            ),
            dtype=np.float64,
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
        if cycles < 3.0:
            warnings_list.append(
                f"Short analysis window: only {cycles:.2f} cycles (< 3 cycles) at "
                f"{dominant:.3f} Hz; frequency accuracy is limited."
            )
        if dominant > 0.4 * fs:
            warnings_list.append(
                f"Dominant frequency {dominant:.3f} Hz approaches Nyquist limit ({nyquist:.3f} Hz)."
            )

    return OscillationResult(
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
        initial_freq_hz: Optional starting frequency guess in Hz. If None, estimated
            automatically via ``compute_oscillation_spectrum``.

    Returns:
        ``DampedSinusoidFit`` containing fitted parameters, frequency uncertainty, and R^2.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    y_arr = np.asarray(intensity, dtype=np.float64)

    if t_arr.ndim != 1 or y_arr.ndim != 1 or t_arr.size != y_arr.size:
        raise ValueError("t and intensity must be equal-length 1D arrays")
    if t_arr.size < 8:
        raise ValueError(
            f"At least 8 samples are required for damped-sinusoid fit, got {t_arr.size}"
        )
    if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("t and intensity must contain only finite values")
    if np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("Timestamps t must be strictly increasing")
    if float(np.std(y_arr)) == 0.0:
        raise ValueError("Cannot fit damped sinusoid to a constant (zero-variance) signal")

    t0 = float(t_arr[0])
    dt = t_arr - t0
    duration = float(dt[-1])
    dt_median = float(np.median(np.diff(t_arr)))
    nyquist = 0.5 / dt_median

    if initial_freq_hz is not None:
        if not math.isfinite(initial_freq_hz) or initial_freq_hz <= 0.0:
            raise ValueError(
                f"initial_freq_hz must be positive and finite, got {initial_freq_hz!r}"
            )
        f0 = float(initial_freq_hz)
    else:
        spec = compute_oscillation_spectrum(t_arr, y_arr)
        if spec.dominant_frequency_hz is not None:
            f0 = spec.dominant_frequency_hz
        elif spec.power.size > 0 and float(np.max(spec.power)) > 0.0:
            f0 = float(spec.frequencies_hz[int(np.argmax(spec.power))])
        else:
            f0 = max(1.0 / duration, 0.1)

    # Initial linear detrend + harmonic projection for robust A0, phi0
    lin_coeffs = np.polyfit(dt, y_arr, deg=1)
    y_det = y_arr - np.polyval(lin_coeffs, dt)
    omega0 = 2.0 * np.pi * f0
    design = np.column_stack([np.cos(omega0 * dt), np.sin(omega0 * dt)])
    ls_coeffs, *_ = np.linalg.lstsq(design, y_det, rcond=None)
    c_cos, c_sin = float(ls_coeffs[0]), float(ls_coeffs[1])
    amp0 = max(math.hypot(c_cos, c_sin), 1e-6 * float(np.std(y_arr)))
    phi0 = math.atan2(-c_sin, c_cos)

    edge_n = max(3, t_arr.size // 5)
    offset0 = float(np.mean(y_arr[-edge_n:]))
    bg_amp0 = float(np.mean(y_arr[:edge_n]) - offset0)
    tau_min = max(1e-3 * duration, 1e-6)
    tau_max = max(1e4 * duration, 10.0)
    tau_init = max(0.5 * duration, tau_min * 2.0)

    f_lo = max(1e-6, 0.5 * f0)
    f_hi = min(nyquist, 1.5 * f0)
    if f_lo >= f_hi:
        f_lo = max(1e-6, 0.25 * nyquist)
        f_hi = nyquist

    p0 = [offset0, bg_amp0, tau_init, amp0, tau_init, min(max(f0, f_lo), f_hi), phi0]
    lower = [-np.inf, -np.inf, tau_min, 0.0, tau_min, f_lo, -2.0 * np.pi]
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
    freq_var = float(pcov[5, 5]) if pcov.shape == (7, 7) else float("nan")
    if math.isfinite(freq_var) and freq_var >= 0.0:
        freq_unc = math.sqrt(freq_var)
    else:
        p0_red = [offset_fit, osc_amp_fit, osc_tau_fit, freq_fit, phase_fit]
        lo_red = [-np.inf, 0.0, tau_min, f_lo, -2.0 * np.pi]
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
        freq_unc = (
            math.sqrt(red_var) if (math.isfinite(red_var) and red_var >= 0.0) else float("nan")
        )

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
    ss_res = float(np.sum((y_arr - y_pred) ** 2))
    ss_tot = float(np.sum((y_arr - float(np.mean(y_arr))) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0

    wrapped_phase = float((phase_fit + math.pi) % (2.0 * math.pi) - math.pi)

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
        positions_px: Strictly increasing 1D sample positions along a line profile (px).
        intensities: Corresponding 1D intensity values.
        min_distance_px: Minimum center-to-center spacing between adjacent streaks (px).
        prominence_sigma: Minimum peak prominence in multiples of estimated noise sigma.

    Returns:
        ``StreakPeakResult`` with sorted Gaussian-refined peaks, FWHMs, and spacings.
    """
    pos = np.asarray(positions_px, dtype=np.float64)
    vals = np.asarray(intensities, dtype=np.float64)

    if pos.ndim != 1 or vals.ndim != 1 or pos.size != vals.size:
        raise ValueError("positions_px and intensities must be equal-length 1D arrays")
    if pos.size < 5:
        raise ValueError(f"At least 5 samples are required for streak peak finding, got {pos.size}")
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(vals))):
        raise ValueError("positions_px and intensities must contain only finite values")
    if np.any(np.diff(pos) <= 0.0):
        raise ValueError("positions_px must be strictly increasing")
    if min_distance_px <= 0.0 or not math.isfinite(min_distance_px):
        raise ValueError(f"min_distance_px must be positive and finite, got {min_distance_px!r}")
    if prominence_sigma <= 0.0 or not math.isfinite(prominence_sigma):
        raise ValueError(f"prominence_sigma must be positive and finite, got {prominence_sigma!r}")

    dx = float(np.median(np.diff(pos)))
    min_dist_bins = max(1, round(min_distance_px / dx))

    # Smooth diffuse background via low-percentile filter wider than individual streaks
    bg_win = min(pos.size, max(min_dist_bins * 3, 15))
    if bg_win % 2 == 0 and bg_win < pos.size:
        bg_win += 1
    background = np.asarray(
        ndimage.percentile_filter(vals, percentile=20, size=bg_win, mode="nearest"),
        dtype=np.float64,
    )
    residual = vals - background

    # First-difference MAD noise estimator (insensitive to smooth halos and sparse peaks)
    diffs = np.diff(vals)
    diff_med = float(np.median(diffs))
    diff_mad = float(np.median(np.abs(diffs - diff_med)))
    noise_sigma = (_MAD_TO_SIGMA * diff_mad) / math.sqrt(2.0)

    dyn_range = float(np.max(residual) - np.min(residual))
    if dyn_range <= 0.0:
        return StreakPeakResult(
            peaks=(),
            centers_px=(),
            fwhms_px=(),
            spacings_px=(),
            mean_spacing_px=None,
            spacing_std_px=None,
        )

    prom_thresh = max(prominence_sigma * noise_sigma, 0.02 * dyn_range)
    raw_indices, _ = signal.find_peaks(residual, distance=min_dist_bins, prominence=prom_thresh)

    if raw_indices.size == 0:
        return StreakPeakResult(
            peaks=(),
            centers_px=(),
            fwhms_px=(),
            spacings_px=(),
            mean_spacing_px=None,
            spacing_std_px=None,
        )

    widths_bins, _, _, _ = signal.peak_widths(residual, raw_indices, rel_height=0.5)

    refined_peaks: list[StreakPeak] = []
    n = pos.size
    for idx_pos, raw_idx in enumerate(raw_indices):
        k = int(raw_idx)
        w_bins = max(float(widths_bins[idx_pos]), 1.5)
        half_win = max(4, round(2.5 * w_bins))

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
        a0 = max(float(vals[k] - b0), 1e-9)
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
                        [-np.inf, 0.0, lo_mu, 0.1 * dx],
                        [np.inf, np.inf, hi_mu, sigma_hi],
                    ),
                    method="trf",
                    maxfev=5000,
                )
                popt, pcov = gauss_result[0], gauss_result[1]
                base_f, amp_f, mu_f, sigma_f = (float(v) for v in popt)
                mu_var = float(pcov[2, 2])
                mu_unc = math.sqrt(mu_var) if (math.isfinite(mu_var) and mu_var >= 0.0) else dx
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
            y_m1, y_0, y_p1 = float(vals[k - 1]), float(vals[k]), float(vals[k + 1])
            denom = y_m1 - 2.0 * y_0 + y_p1
            delta = (0.5 * (y_m1 - y_p1) / denom) if denom < 0.0 else 0.0
            delta = max(-0.5, min(0.5, delta))
            center_fallback = float(pos[k]) + delta * dx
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
