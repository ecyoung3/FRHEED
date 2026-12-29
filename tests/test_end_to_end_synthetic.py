"""End-to-end integration test linking ``SyntheticRheedCamera`` to ``frheed.core`` analysis."""

import numpy as np

from frheed.cameras import synthetic
from frheed.core import analysis, models, physics, roi


def test_synthetic_camera_to_core_growth_rate_and_streak_spacing() -> None:
    """Stream synthetic RHEED frames into core ROI, kymograph, and spectral pipelines."""
    true_growth_rate = 0.75  # ML/s
    true_streak_spacing = 48.0  # px
    sim_fps = 25.0
    width, height = 320, 240
    n_frames = 250  # 10 s -> 7.5 full oscillation cycles

    with synthetic.SyntheticRheedCamera(
        shape=(height, width),
        fps=sim_fps,
        growth_rate_ml_s=true_growth_rate,
        streak_spacing_px=true_streak_spacing,
        reconstruction_order=1,
        noise_std=1.5,
        realtime=False,
        seed=42,
    ) as cam:
        cam.start()
        specular_roi = roi.RectRoi(
            roi_id="specular",
            x1=width / 2 - 14,
            y1=height * 0.35 - 14,
            x2=width / 2 + 14,
            y2=height * 0.35 + 14,
            label="Specular",
        )
        streak_line = roi.LineRoi(
            roi_id="streaks",
            x1=20.0,
            y1=height * 0.35,
            x2=width - 20.0,
            y2=height * 0.35,
            width_px=15.0,
            label="Streak scan",
        )

        kymograph = roi.KymographBuffer()
        times: list[float] = []
        intensities: list[float] = []
        first_profile: models.LineProfileResult | None = None

        for _ in range(n_frames):
            frame = cam.read_frame()
            stats = specular_roi.stats(frame)
            times.append(stats.timestamp_s)
            intensities.append(stats.mean)

            profile = roi.extract_line_profile(frame, streak_line)
            kymograph.append(profile)
            if first_profile is None:
                first_profile = profile

        # Shift streak spacing to simulate a compressively strained film (+8% larger lattice
        # parameter -> ~7.4% narrower streak spacing) and verify calibration transfer.
        strained_spacing = true_streak_spacing / 1.08
        cam.set_parameter("StreakSpacingPx", strained_spacing)
        film_profile = roi.extract_line_profile(cam.read_frame(), streak_line)

        cam.stop()

    assert first_profile is not None
    assert kymograph.num_frames == n_frames
    assert kymograph.image.shape[0] > 0
    assert kymograph.image.shape[1] == n_frames

    # 1. Verify growth-rate recovery from specular ROI oscillations
    spec = analysis.compute_oscillation_spectrum(
        np.asarray(times, dtype=np.float64),
        np.asarray(intensities, dtype=np.float64),
        min_freq_hz=0.1,
    )
    assert spec.method is models.SpectrumMethod.FFT
    assert spec.dominant_frequency_hz is not None
    rel_err = abs(spec.dominant_frequency_hz - true_growth_rate) / true_growth_rate
    assert rel_err < 0.02

    # 2. Verify streak-spacing recovery and substrate-referenced lattice calibration
    peak_res = analysis.find_streak_peaks(
        first_profile.positions_px,
        first_profile.intensities,
        min_distance_px=20.0,
        prominence_sigma=3.0,
    )
    assert peak_res.mean_spacing_px is not None
    assert abs(peak_res.mean_spacing_px - true_streak_spacing) < 1.0

    # Calibrate camera constant on GaAs(001) [110] and recover shifted film lattice spacing
    d_gaas_110 = 3.99749  # Angstroms, GaAs(001) [110] surface row spacing
    k_cam = physics.camera_constant(peak_res.mean_spacing_px, d_gaas_110)

    film_peaks = analysis.find_streak_peaks(
        film_profile.positions_px,
        film_profile.intensities,
        min_distance_px=20.0,
        prominence_sigma=3.0,
    )
    assert film_peaks.mean_spacing_px is not None
    recovered_film_d = physics.lattice_spacing_from_streaks(film_peaks.mean_spacing_px, k_cam)
    expected_film_d = d_gaas_110 * 1.08
    assert abs(recovered_film_d - expected_film_d) / expected_film_d < 0.02
