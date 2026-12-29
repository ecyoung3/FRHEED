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
        saved_frame1_data = None
        for idx in range(5):
            fa = cam_a.read_frame()
            fb = cam_b.read_frame()
            if idx == 0:
                saved_frame1_data = fa.data.copy()
            assert fa.frame_id == idx + 1
            assert fa.shape == (120, 160)
            assert fa.data.dtype == np.uint8
            assert fa.bit_depth == 8
            assert fa.pixel_format == synthetic.SyntheticPixelFormat.MONO8
            np.testing.assert_array_equal(fa.data, fb.data)

        # ResetPhase reproduces the original frame 1 identically
        assert saved_frame1_data is not None
        cam_a.execute_command("ResetPhase")
        f_reset = cam_a.read_frame()
        np.testing.assert_array_equal(f_reset.data, saved_frame1_data)


def test_mono8_and_mono16_dynamic_range_without_default_saturation() -> None:
    with synthetic.SyntheticRheedCamera(
        shape=(128, 160),
        pixel_format=synthetic.SyntheticPixelFormat.MONO8,
        noise_std=0.0,
        realtime=False,
    ) as cam:
        cam.start()
        f8 = cam.read_frame()
        assert f8.data.dtype == np.uint8
        assert f8.bit_depth == 8
        assert 80 < f8.data.max() < 255

        cam.set_parameter("PixelFormat", synthetic.SyntheticPixelFormat.MONO16)
        f16 = cam.read_frame()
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


def test_exposure_and_gain_scaling_and_parameter_listing() -> None:
    with synthetic.SyntheticRheedCamera(
        shape=(80, 100), exposure_us=10_000.0, gain_db=0.0, noise_std=0.0, realtime=False
    ) as cam:
        params = {p.name: p for p in cam.list_parameters()}
        for expected_name in (
            "ExposureTime",
            "Gain",
            "AcquisitionFrameRate",
            "GrowthRateMLPerSec",
            "StreakSpacingPx",
            "NoiseStd",
            "PixelFormat",
            "Width",
            "Height",
            "ResetPhase",
        ):
            assert expected_name in params

        cam.start()
        mean_nom = cam.read_frame().data.mean()

        cam.set_parameter("ExposureTime", 20_000.0)
        assert cam.get_parameter("ExposureTime") == pytest.approx(20_000.0)
        cam.execute_command("ResetPhase")
        assert cam.read_frame().data.mean() > mean_nom * 1.5

        cam.set_parameter("ExposureTime", 10_000.0)
        cam.set_parameter("Gain", 6.0)
        assert cam.get_parameter("Gain") == pytest.approx(6.0)
        cam.execute_command("ResetPhase")
        assert cam.read_frame().data.mean() > mean_nom * 1.5


@pytest.mark.parametrize(
    ("param_name", "new_value"),
    [
        ("GrowthRateMLPerSec", 1.25),
        ("StreakSpacingPx", 30.0),
        ("ReconstructionOrder", 4),
        ("NoiseStd", 2.0),
    ],
)
def test_parameter_set_get_roundtrip(
    param_name: str,
    new_value: base.CameraParameterValue,
) -> None:
    with synthetic.SyntheticRheedCamera(shape=(80, 100), noise_std=0.0, realtime=False) as cam:
        cam.set_parameter(param_name, new_value)
        actual = cam.get_parameter(param_name)
        if isinstance(new_value, float):
            assert actual == pytest.approx(new_value)
        else:
            assert actual == new_value


@pytest.mark.parametrize(
    ("param_name", "bad_value"),
    [
        ("ExposureTime", -5.0),
        ("PixelFormat", "RGB24"),
        ("Width", 200),
    ],
)
def test_invalid_set_parameter_raises(
    param_name: str,
    bad_value: base.CameraParameterValue,
) -> None:
    with (
        synthetic.SyntheticRheedCamera(shape=(80, 100), realtime=False) as cam,
        pytest.raises(base.CameraParameterError),
    ):
        cam.set_parameter(param_name, bad_value)


def test_unknown_parameter_and_command_raise() -> None:
    with synthetic.SyntheticRheedCamera(shape=(80, 100), realtime=False) as cam:
        with pytest.raises(base.CameraParameterError, match="Unknown synthetic camera parameter"):
            cam.get_parameter("UnknownParam")
        with pytest.raises(base.CameraParameterError, match="Unknown synthetic camera command"):
            cam.execute_command("UnknownCmd")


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
        cam.set_parameter("AcquisitionFrameRate", 0.5)
        cam.execute_command("ResetPhase")
        cam.read_frame(timeout_s=0.1)
        with pytest.raises(base.CameraTimeoutError):
            cam.read_frame(timeout_s=0.01)


def test_mid_stream_fps_change_keeps_timestamps_monotonic() -> None:
    with synthetic.SyntheticRheedCamera(
        shape=(64, 64), fps=30.0, noise_std=0.0, realtime=False
    ) as cam:
        cam.start()
        timestamps = [cam.read_frame().timestamp_s for _ in range(10)]
        cam.set_parameter("AcquisitionFrameRate", 60.0)
        timestamps.extend(cam.read_frame().timestamp_s for _ in range(10))

        diffs = np.diff(np.asarray(timestamps, dtype=np.float64))
        assert np.all(diffs > 0)
        assert diffs[0] == pytest.approx(1.0 / 30.0, rel=1e-6)
        assert diffs[-1] == pytest.approx(1.0 / 60.0, rel=1e-6)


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
