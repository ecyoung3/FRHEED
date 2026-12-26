"""Unit tests for ``frheed.core.analysis`` and end-to-end RHEED pipelines."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest

from frheed.core import analysis, materials, models, physics, roi

OscFactory = Callable[..., tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]
FrameFactory = Callable[..., models.Frame]


def test_apply_cutoffs_bounds_and_nonfinite_filtering() -> None:
    x = np.array([0.0, 1.0, np.nan, 2.0, 3.0, np.inf, 4.0])
    y = np.array([10.0, 20.0, 30.0, 40.0, np.nan, 60.0, 70.0])

    xf, yf = analysis.apply_cutoffs(x, y, min_val=1.0, max_val=3.5)
    assert xf.tolist() == [1.0, 2.0]
    assert yf.tolist() == [20.0, 40.0]

    xe, ye = analysis.apply_cutoffs(x, y, min_val=5.0, max_val=1.0)
    assert xe.size == 0
    assert ye.size == 0

    xe2, ye2 = analysis.apply_cutoffs([], [])
    assert xe2.size == 0
    assert ye2.size == 0


def test_check_sampling_uniformity_modes() -> None:
    t_clean = np.linspace(0, 10, 201)
    is_uni, cv, warns = analysis.check_sampling_uniformity(t_clean)
    assert is_uni is True
    assert cv < 1e-12
    assert warns == []

    rng = np.random.default_rng(10)
    t_jitter = np.cumsum(np.maximum(0.01, rng.normal(0.05, 0.012, size=200)))
    is_uni_j, cv_j, warns_j = analysis.check_sampling_uniformity(t_jitter)
    assert is_uni_j is False
    assert cv_j > 0.05
    assert any("jitter" in w.lower() for w in warns_j)

    t_gap = np.delete(t_clean, [40, 41, 100])
    is_uni_g, _, warns_g = analysis.check_sampling_uniformity(t_gap)
    assert is_uni_g is False
    assert any("dropped" in w.lower() for w in warns_g)

    t_bad = np.array([0.0, 0.1, 0.1, 0.2])
    is_uni_b, _, warns_b = analysis.check_sampling_uniformity(t_bad)
    assert is_uni_b is False
    assert any("monotonic" in w.lower() for w in warns_b)


def test_compute_fft_and_lombscargle_helpers_directly() -> None:
    f_true = 0.85
    t = np.linspace(0, 20, 401)
    y = 10.0 * np.cos(2.0 * np.pi * f_true * t)
    dt_mean = float((t[-1] - t[0]) / (t.size - 1))

    freqs_fft, pwr_fft = analysis.compute_fft_spectrum(
        y, dt_mean, min_freq_hz=0.05, max_freq_hz=5.0, zero_pad_factor=4
    )
    assert abs(float(freqs_fft[int(np.argmax(pwr_fft))]) - f_true) < 0.02

    freqs_ls, pwr_ls = analysis.compute_lombscargle_spectrum(
        t, y, min_freq_hz=0.0, max_freq_hz=5.0, zero_pad_factor=4
    )
    assert freqs_ls[0] > 0
    assert abs(float(freqs_ls[int(np.argmax(pwr_ls))]) - f_true) < 0.02


def test_oscillation_spectrum_clean_uniform_off_bin_frequency(
    oscillation_factory: OscFactory,
) -> None:
    f_true = 0.73
    t, intensity = oscillation_factory(
        duration_s=20.0, fps=20.0, freq_hz=f_true, noise_std=1.0, seed=1
    )
    res = analysis.compute_oscillation_spectrum(t, intensity)

    assert res.method is models.SpectrumMethod.FFT
    assert res.dominant_frequency_hz is not None
    assert abs(res.dominant_frequency_hz - f_true) / f_true < 0.01
    assert res.warnings == ()


def test_oscillation_spectrum_scale_invariance(oscillation_factory: OscFactory) -> None:
    f_true = 0.88
    t, intensity = oscillation_factory(duration_s=18.0, fps=25.0, freq_hz=f_true, seed=2)
    res_lo = analysis.compute_oscillation_spectrum(t, intensity * 1e-4)
    res_hi = analysis.compute_oscillation_spectrum(t, intensity * 1e4)

    assert res_lo.dominant_frequency_hz is not None
    assert res_hi.dominant_frequency_hz is not None
    assert res_lo.dominant_frequency_hz == pytest.approx(res_hi.dominant_frequency_hz, rel=1e-9)
    assert abs(res_lo.dominant_frequency_hz - f_true) / f_true < 0.01


def test_oscillation_spectrum_strong_exponential_decay_and_drift(
    oscillation_factory: OscFactory,
) -> None:
    f_true = 0.62
    t, intensity = oscillation_factory(
        duration_s=20.0,
        fps=20.0,
        freq_hz=f_true,
        bg_amp=150.0,
        bg_tau_s=4.0,
        osc_amp=25.0,
        osc_tau_s=6.0,
        noise_std=1.0,
        seed=3,
    )
    res = analysis.compute_oscillation_spectrum(t, intensity, detrend_order=2)
    assert res.dominant_frequency_hz is not None
    assert abs(res.dominant_frequency_hz - f_true) / f_true < 0.02


def test_oscillation_spectrum_jittered_and_dropped_frames_uses_lombscargle(
    oscillation_factory: OscFactory,
) -> None:
    f_true = 0.85
    t, intensity = oscillation_factory(
        duration_s=20.0,
        fps=20.0,
        freq_hz=f_true,
        jitter_std_frac=0.15,
        drop_fraction=0.15,
        noise_std=1.5,
        seed=4,
    )
    res = analysis.compute_oscillation_spectrum(t, intensity, method=models.SpectrumMethod.AUTO)
    assert res.method is models.SpectrumMethod.LOMB_SCARGLE
    assert res.dominant_frequency_hz is not None
    assert abs(res.dominant_frequency_hz - f_true) / f_true < 0.02
    assert len(res.warnings) > 0


def test_oscillation_spectrum_low_snr_and_clipped_signals(
    oscillation_factory: OscFactory,
) -> None:
    f_true = 1.15
    t_low, y_low = oscillation_factory(
        duration_s=25.0, fps=25.0, freq_hz=f_true, osc_amp=8.0, bg_amp=10.0, noise_std=10.0, seed=5
    )
    res_low = analysis.compute_oscillation_spectrum(t_low, y_low)
    assert res_low.dominant_frequency_hz is not None
    assert abs(res_low.dominant_frequency_hz - f_true) / f_true < 0.02

    t_clip, y_clip = oscillation_factory(
        duration_s=20.0,
        fps=25.0,
        freq_hz=0.65,
        offset=220.0,
        bg_amp=0.0,
        osc_amp=60.0,
        osc_tau_s=50.0,
        noise_std=0.5,
        clip_max=255.0,
        seed=6,
    )
    res_clip = analysis.compute_oscillation_spectrum(t_clip, y_clip)
    assert res_clip.dominant_frequency_hz is not None
    assert abs(res_clip.dominant_frequency_hz - 0.65) / 0.65 < 0.02


def test_oscillation_spectrum_edge_cases_flatline_short_window_and_invalid(
    oscillation_factory: OscFactory,
) -> None:
    t = np.linspace(0, 10, 200)
    flat = np.full_like(t, 42.0)
    res_flat = analysis.compute_oscillation_spectrum(t, flat)
    assert res_flat.dominant_frequency_hz is None
    assert res_flat.peak_frequencies_hz == ()
    assert any("zero variance" in w.lower() for w in res_flat.warnings)

    t_short, y_short = oscillation_factory(
        duration_s=2.2, fps=30.0, freq_hz=1.0, bg_amp=0.0, osc_tau_s=20.0, noise_std=0.2, seed=7
    )
    res_short = analysis.compute_oscillation_spectrum(t_short, y_short)
    assert any("short analysis window" in w.lower() for w in res_short.warnings)

    y_nan = np.sin(t)
    y_nan[10] = np.nan
    with pytest.raises(ValueError, match="finite"):
        analysis.compute_oscillation_spectrum(t, y_nan)

    y_inf = np.sin(t)
    y_inf[5] = np.inf
    with pytest.raises(ValueError, match="finite"):
        analysis.compute_oscillation_spectrum(t, y_inf)

    with pytest.raises(ValueError, match="At least 8"):
        analysis.compute_oscillation_spectrum(t[:6], np.sin(t[:6]))

    t_nonmono = t.copy()
    t_nonmono[20] = t_nonmono[19]
    with pytest.raises(ValueError, match="strictly increasing"):
        analysis.compute_oscillation_spectrum(t_nonmono, np.sin(t))


def test_fit_damped_sinusoid_with_and_without_background_drift(
    oscillation_factory: OscFactory,
) -> None:
    f_true = 0.78
    t, y = oscillation_factory(
        duration_s=18.0,
        fps=20.0,
        freq_hz=f_true,
        offset=90.0,
        bg_amp=50.0,
        bg_tau_s=5.0,
        osc_amp=35.0,
        osc_tau_s=10.0,
        noise_std=1.0,
        seed=11,
    )
    fit = analysis.fit_damped_sinusoid(t, y)
    assert abs(fit.frequency_hz - f_true) / f_true < 0.005
    assert np.isfinite(fit.frequency_uncertainty_hz)
    assert fit.frequency_uncertainty_hz > 0
    assert fit.r_squared > 0.98
    assert np.sqrt(np.mean((fit.evaluate(t) - y) ** 2)) < 1.5

    t2, y2 = oscillation_factory(
        duration_s=15.0,
        fps=20.0,
        freq_hz=0.92,
        offset=100.0,
        bg_amp=0.0,
        osc_amp=30.0,
        osc_tau_s=12.0,
        noise_std=1.0,
        seed=12,
    )
    fit2 = analysis.fit_damped_sinusoid(t2, y2)
    assert abs(fit2.frequency_hz - 0.92) / 0.92 < 0.005
    assert np.isfinite(fit2.frequency_uncertainty_hz)
    assert fit2.frequency_uncertainty_hz > 0
    assert fit2.r_squared > 0.98


def test_find_streak_peaks_subpixel_accuracy_and_reconstruction(
    rheed_frame_factory: FrameFactory,
) -> None:
    spacing_true = 44.35
    sigma_true = 2.6
    fwhm_true = 2.354820045 * sigma_true
    center_x = 160.25

    frame = rheed_frame_factory(
        height=180,
        width=320,
        bit_depth=12,
        streak_spacing_px=spacing_true,
        streak_sigma_px=sigma_true,
        num_integer_orders=2,
        center_x=center_x,
        streak_amp=2000.0,
        specular_amp=0.0,
        halo_amp=180.0,
        readout_noise_std=6.0,
        add_poisson_noise=True,
        seed=33,
    )
    profile = roi.extract_line_profile(
        frame, roi.LineRoi("streaks", x1=20.0, y1=80.0, x2=300.0, y2=80.0, width_px=21.0)
    )
    res = analysis.find_streak_peaks(
        profile.positions_px, profile.intensities, min_distance_px=20.0
    )

    assert len(res.peaks) == 5
    expected_centers = [center_x - 20.0 + k * spacing_true for k in range(-2, 3)]
    for est, exp in zip(res.centers_px, expected_centers, strict=True):
        assert abs(est - exp) < 0.15
    assert res.mean_spacing_px is not None
    assert abs(res.mean_spacing_px - spacing_true) < 0.15
    for fwhm in res.fwhms_px:
        assert fwhm == pytest.approx(fwhm_true, rel=0.08)

    frame_2x = rheed_frame_factory(
        height=180,
        width=320,
        bit_depth=12,
        streak_spacing_px=spacing_true,
        streak_sigma_px=2.0,
        num_integer_orders=2,
        center_x=center_x,
        streak_amp=2000.0,
        reconstruction_order=2,
        reconstruction_amp_ratio=0.3,
        specular_amp=0.0,
        readout_noise_std=4.0,
        add_poisson_noise=False,
        seed=34,
    )
    prof_2x = roi.extract_line_profile(
        frame_2x, roi.LineRoi("recon", x1=20.0, y1=80.0, x2=300.0, y2=80.0, width_px=15.0)
    )
    res_2x = analysis.find_streak_peaks(
        prof_2x.positions_px, prof_2x.intensities, min_distance_px=12.0
    )
    assert len(res_2x.peaks) == 9
    assert res_2x.mean_spacing_px == pytest.approx(spacing_true / 2.0, abs=0.2)

    flat_res = analysis.find_streak_peaks(np.arange(100, dtype=np.float64), np.full(100, 15.0))
    assert flat_res == analysis.StreakPeakResult.empty()


def test_end_to_end_substrate_calibrated_strain_pipeline(
    rheed_frame_factory: FrameFactory,
) -> None:
    """Calibrate camera constant on GaAs(001) [110] and recover 50% relaxed InAs strain."""
    gaas = materials.MATERIAL_LIBRARY["GaAs"]
    inas = materials.MATERIAL_LIBRARY["InAs"]
    d_sub = materials.surface_row_spacing_angstrom(gaas, "(001)", "[110]")

    k_true = 200.0
    s_sub_true = k_true / d_sub

    a_film_true = 0.5 * (gaas.a_angstrom + inas.a_angstrom)
    d_film_true = a_film_true / np.sqrt(2.0)
    s_film_true = k_true / d_film_true

    sub_frame = rheed_frame_factory(
        bit_depth=12,
        streak_spacing_px=s_sub_true,
        streak_amp=2200.0,
        specular_amp=0.0,
        readout_noise_std=4.0,
        seed=50,
    )
    film_frame = rheed_frame_factory(
        bit_depth=12,
        streak_spacing_px=s_film_true,
        streak_amp=2200.0,
        specular_amp=0.0,
        readout_noise_std=4.0,
        seed=51,
    )

    line = roi.LineRoi("cal", x1=25.0, y1=80.0, x2=295.0, y2=80.0, width_px=25.0)
    sub_prof = roi.extract_line_profile(sub_frame, line)
    film_prof = roi.extract_line_profile(film_frame, line)

    sub_peaks = analysis.find_streak_peaks(
        sub_prof.positions_px, sub_prof.intensities, min_distance_px=25.0
    )
    film_peaks = analysis.find_streak_peaks(
        film_prof.positions_px, film_prof.intensities, min_distance_px=25.0
    )

    assert sub_peaks.mean_spacing_px is not None
    assert film_peaks.mean_spacing_px is not None

    k_est = physics.camera_constant(sub_peaks.mean_spacing_px, d_sub)
    d_film_est = physics.lattice_spacing_from_streaks(film_peaks.mean_spacing_px, k_est)
    a_film_est = d_film_est * float(np.sqrt(2.0))

    eps_est = physics.in_plane_strain(a_film_est, inas.a_angstrom)
    eps_true = physics.in_plane_strain(a_film_true, inas.a_angstrom)
    r_est = physics.strain_relaxation(a_film_est, gaas.a_angstrom, inas.a_angstrom)

    assert abs(eps_est - eps_true) < 0.002
    assert abs(r_est - 0.5) < 0.03
