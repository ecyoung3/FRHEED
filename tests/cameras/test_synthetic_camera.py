"""Unit tests for ``frheed.cameras.synthetic`` (``SyntheticRheedCamera``)."""

import time

import numpy as np
import pytest

from frheed.cameras import base, synthetic


def test_protocol_and_deterministic_seeded_frames() -> None:
    cam_a = synthetic.SyntheticRheedCamera(shape=(120, 160), seed=123, realtime=False)
    cam_b = synthetic.SyntheticRheedCamera(shape=(120, 160), seed=123, realtime=False)
    assert isinstance(cam_a, base.CameraSource)
    assert cam_a.sensor_shape == (120, 160)

    with cam_a, cam_b:
        cam_a.start()
        cam_b.start()
        for idx in range(5):
            fa = cam_a.read_frame()
            fb = cam_b.read_frame()
            assert fa.frame_id == idx + 1
            assert fa.shape == (120, 160)
            assert fa.data.dtype == np.uint8
            assert fa.bit_depth == 8
            assert fa.pixel_format == synthetic.SyntheticPixelFormat.MONO8
            np.testing.assert_array_equal(fa.data, fb.data)


def test_mono8_and_mono16_dynamic_range_without_default_saturation() -> None:
    with synthetic.SyntheticRheedCamera(
        shape=(128, 160),
        pixel_format=synthetic.SyntheticPixelFormat.MONO8,
        noise_std=0.0,
        realtime=False,
    ) as cam8:
        cam8.start()
        f8 = cam8.read_frame()
        assert f8.data.dtype == np.uint8
        assert f8.bit_depth == 8
        assert 80 < f8.data.max() < 255

    with synthetic.SyntheticRheedCamera(
        shape=(128, 160),
        pixel_format=synthetic.SyntheticPixelFormat.MONO16,
        noise_std=0.0,
        realtime=False,
    ) as cam16:
        cam16.start()
        f16 = cam16.read_frame()
        assert f16.data.dtype == np.uint16
        assert f16.bit_depth == 16
        assert f16.pixel_format == synthetic.SyntheticPixelFormat.MONO16
        assert 20_000 < f16.data.max() < 65_535


def test_physical_rheed_shadow_edge_and_streak_spacing() -> None:
    spacing = 40.0
    with synthetic.SyntheticRheedCamera(
        shape=(200, 320),
        streak_spacing_px=spacing,
        reconstruction_order=1,
        noise_std=0.0,
        realtime=False,
    ) as cam:
        cam.start()
        frame = cam.read_frame()
        img = frame.data.astype(np.float64)

        shadow_y = int(cam.shadow_edge_y)
        above_mean = img[int(0.25 * shadow_y) : int(0.8 * shadow_y), :].mean()
        below_mean = img[min(img.shape[0] - 1, shadow_y + 15) :, :].mean()
        assert above_mean > 2.5 * below_mean

        spec_x, spec_y = cam.specular_position
        y_band_top = int(spec_y + 35)
        y_band_bot = shadow_y - 15
        profile = img[y_band_top:y_band_bot, :].mean(axis=0)
        x0 = round(spec_x)
        x_plus = round(spec_x + spacing)
        x_minus = round(spec_x - spacing)
        x_mid = round(spec_x + spacing / 2.0)
        assert profile[x0] > profile[x_mid] * 1.4
        assert profile[x_plus] > profile[x_mid] * 1.2
        assert profile[x_minus] > profile[x_mid] * 1.2


def test_specular_oscillation_frequency_matches_configured_growth_rate() -> None:
    true_rate_ml_s = 0.5
    fps = 30.0
    n_frames = 300  # 10 seconds -> 5 full monolayer oscillations

    with synthetic.SyntheticRheedCamera(
        shape=(120, 160),
        fps=fps,
        growth_rate_ml_s=true_rate_ml_s,
        damping_tau_s=40.0,
        noise_std=0.5,
        seed=7,
        realtime=False,
    ) as cam:
        cam.start()
        sx, sy = cam.specular_position
        x1, x2 = int(sx - 6), int(sx + 7)
        y1, y2 = int(sy - 6), int(sy + 7)

        times: list[float] = []
        means: list[float] = []
        for _ in range(n_frames):
            frame = cam.read_frame()
            times.append(frame.timestamp_s)
            means.append(float(frame.data[y1:y2, x1:x2].mean()))

        assert cam.real_fps == pytest.approx(fps, rel=1e-3)

    t_arr = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(means, dtype=np.float64)
    assert np.all(np.diff(t_arr) > 0)

    t_rel = t_arr - t_arr[0]
    poly = np.polyfit(t_rel, y_arr, 1)
    detrended = y_arr - np.polyval(poly, t_rel)
    windowed = detrended * np.hanning(len(detrended))
    n_fft = len(windowed) * 8
    dt = (t_rel[-1] - t_rel[0]) / (len(t_rel) - 1)
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    psd = np.abs(np.fft.rfft(windowed, n=n_fft)) ** 2
    psd[0] = 0.0
    f_est = freqs[np.argmax(psd)]

    assert abs(f_est - true_rate_ml_s) / true_rate_ml_s < 0.02


def test_lifecycle_guards_and_realtime_mode() -> None:
    cam = synthetic.SyntheticRheedCamera(shape=(64, 64), fps=100.0, realtime=True, noise_std=0.0)
    with pytest.raises(base.CameraError, match="opened"):
        cam.start()
    with pytest.raises(base.CameraError, match="not open"):
        cam.read_frame()
    with pytest.raises(base.CameraError, match="must be open"):
        cam.list_parameters()
    with pytest.raises(base.CameraError, match="must be open"):
        cam.get_parameter("Gain")
    with pytest.raises(base.CameraError, match="must be open"):
        cam.set_parameter("Gain", 1.0)
    with pytest.raises(base.CameraError, match="must be open"):
        cam.execute_command("ResetPhase")

    with cam:
        with pytest.raises(base.CameraError, match="not streaming"):
            cam.read_frame()
        cam.start()
        t0 = time.perf_counter()
        f1 = cam.read_frame()
        f2 = cam.read_frame()
        elapsed = time.perf_counter() - t0
        assert f2.timestamp_s > f1.timestamp_s
        assert elapsed >= 0.005

        with pytest.raises(ValueError, match="finite"):
            cam.read_frame(timeout_s=np.nan)

    # Low FPS in realtime mode honors timeout_s instead of sleeping the full period
    with synthetic.SyntheticRheedCamera(
        shape=(64, 64), fps=0.5, realtime=True, noise_std=0.0
    ) as slow_cam:
        slow_cam.start()
        slow_cam.read_frame(timeout_s=0.1)
        with pytest.raises(base.CameraTimeoutError):
            slow_cam.read_frame(timeout_s=0.01)


@pytest.mark.parametrize(
    ("bad_kwargs", "match"),
    [
        ({"fps": np.nan}, "fps must be finite"),
        ({"fps": np.inf}, "fps must be finite"),
        ({"gain_db": 100.0}, "gain_db must be finite"),
        ({"noise_std": -1.0}, "noise_std must be finite"),
        ({"reconstruction_order": 0}, "reconstruction_order must be int"),
        ({"exposure_us": True}, "exposure_us must be float/int"),
    ],
)
def test_invalid_constructor_args_raise_value_error(
    bad_kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        synthetic.SyntheticRheedCamera(shape=(64, 64), **bad_kwargs)  # type: ignore[arg-type]
