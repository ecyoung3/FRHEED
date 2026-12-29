"""Unit tests for ``frheed.cameras.usb_camera`` (``OpenCVUsbCamera``)."""

import time

import cv2
import numpy as np
import pytest

from frheed.cameras import base, usb_camera

from . import _fake_usb


def test_init_does_not_probe_indices_and_sensor_shape_is_height_width() -> None:
    calls: list[tuple[int | str, int]] = []
    fake_cap = _fake_usb.FakeVideoCapture(width=640, height=480)

    def factory(src: int | str, api: int) -> _fake_usb.FakeVideoCapture:
        calls.append((src, api))
        return fake_cap

    cam = usb_camera.OpenCVUsbCamera(2, backend=0, capture_factory=factory)
    assert isinstance(cam, base.CameraSource)
    assert calls == []
    assert not cam.is_open

    with cam:
        assert calls == [(2, 0)]
        assert cam.is_open
        assert cam.sensor_shape == (480, 640)

    assert fake_cap.released
    assert not cam.is_open
    assert cam.sensor_shape == (0, 0)


def test_open_accepts_discovery_usb_id_and_rejects_bool_source() -> None:
    seen: list[int | str] = []
    fake_cap = _fake_usb.FakeVideoCapture(width=160, height=120)

    def factory(src: int | str, api: int) -> _fake_usb.FakeVideoCapture:
        _ = api
        seen.append(src)
        return fake_cap

    cam = usb_camera.OpenCVUsbCamera("usb:0", backend=0, capture_factory=factory)
    assert cam.info.camera_id == "usb:0"
    with cam:
        assert seen == [0]

    with pytest.raises(TypeError, match="not bool"):
        usb_camera.OpenCVUsbCamera(True)


def test_grayscale_color_and_uint16_frame_conversion() -> None:
    bgr = np.zeros((40, 60, 3), dtype=np.uint8)
    bgr[:, :, 2] = 200  # pure red channel in BGR
    mono16 = np.full((40, 60), 12345, dtype=np.uint16)
    float_bgr = np.full((40, 60, 3), 300.0, dtype=np.float32)  # exceeds 255 -> must clip, not wrap

    cap_gray = _fake_usb.FakeVideoCapture(
        width=60,
        height=40,
        frames=[(True, bgr.copy()), (True, mono16.copy()), (True, float_bgr)],
    )
    with usb_camera.OpenCVUsbCamera(
        0, to_grayscale=True, capture_factory=lambda s, a: cap_gray
    ) as cam:
        cam.start()
        f1 = cam.read_frame()
        assert f1.shape == (40, 60)
        assert f1.data.ndim == 2
        assert f1.data.dtype == np.uint8
        assert f1.bit_depth == 8
        assert f1.pixel_format == "Mono8"
        assert f1.frame_id == 1
        assert f1.hardware_timestamp_ns is None
        # BT.601 luma for pure red (R=200): ~0.299 * 200 = 60
        assert 58 <= f1.data[0, 0] <= 62

        f2 = cam.read_frame()
        assert f2.data.dtype == np.uint16
        assert f2.bit_depth == 16
        assert f2.pixel_format == "Mono16"
        assert f2.data[0, 0] == 12345
        assert f2.timestamp_s >= f1.timestamp_s

        f3 = cam.read_frame()
        assert f3.data.dtype == np.uint8
        assert f3.data[0, 0] == 255

    bgra = np.zeros((40, 60, 4), dtype=np.uint8)
    two_ch = np.zeros((40, 60, 2), dtype=np.uint8)
    cap_color = _fake_usb.FakeVideoCapture(
        width=60, height=40, frames=[(True, bgr.copy()), (True, bgra), (True, two_ch)]
    )
    with usb_camera.OpenCVUsbCamera(
        0, to_grayscale=False, capture_factory=lambda s, a: cap_color
    ) as cam:
        cam.start()
        f_col = cam.read_frame()
        assert f_col.data.shape == (40, 60, 3)
        assert f_col.pixel_format == "BGR8"
        assert f_col.bit_depth == 8

        f_bgra = cam.read_frame()
        assert f_bgra.pixel_format == "BGRA8"

        with pytest.raises(base.CameraError, match="channel count"):
            cam.read_frame()


def test_manual_exposure_sets_auto_exposure_property_first() -> None:
    fake_cap = _fake_usb.FakeVideoCapture(width=320, height=240)
    with usb_camera.OpenCVUsbCamera(0, capture_factory=lambda s, a: fake_cap) as cam:
        cam.set_parameter("Exposure", -4.0)
        assert fake_cap.set_calls == [
            (cv2.CAP_PROP_AUTO_EXPOSURE, 0.25),
            (cv2.CAP_PROP_EXPOSURE, -4.0),
        ]
        assert cam.get_parameter("Exposure") == pytest.approx(-4.0)
        assert cam.get_parameter("AutoExposure") == pytest.approx(0.25)

        cam.set_parameter("Gain", 12.5)
        assert cam.get_parameter("Gain") == pytest.approx(12.5)

        params = {p.name: p for p in cam.list_parameters()}
        assert "Exposure" in params
        assert params["FPS"].unit == "Hz"
        assert params["Width"].unit == "px"
        assert params["Width"].value == 320
        assert params["Height"].value == 240

        with pytest.raises(base.CameraParameterError, match="Unknown USB"):
            cam.get_parameter("DoesNotExist")
        with pytest.raises(base.CameraParameterError, match="does not support command"):
            cam.execute_command("DeviceReset")
        with pytest.raises(base.CameraParameterError, match="numeric value"):
            cam.set_parameter("Gain", True)
        with pytest.raises(base.CameraParameterError, match="finite"):
            cam.set_parameter("Gain", np.nan)
        with pytest.raises(base.CameraParameterError, match="whole number"):
            cam.set_parameter("Width", 640.5)
        with pytest.raises(base.CameraParameterError, match="positive"):
            cam.set_parameter("Width", 0)


def test_rejected_property_raises_parameter_error() -> None:
    fake_cap = _fake_usb.FakeVideoCapture(reject_props={cv2.CAP_PROP_GAIN})
    with (
        usb_camera.OpenCVUsbCamera(0, capture_factory=lambda s, a: fake_cap) as cam,
        pytest.raises(base.CameraParameterError, match="rejected"),
    ):
        cam.set_parameter("Gain", 5.0)


def test_incomplete_frame_iterative_retry_and_wall_clock_timeout() -> None:
    good = np.full((32, 48), 99, dtype=np.uint8)
    cap_retry = _fake_usb.FakeVideoCapture(
        width=48,
        height=32,
        frames=[(False, None), (False, None), (True, good)],
    )
    with usb_camera.OpenCVUsbCamera(0, capture_factory=lambda s, a: cap_retry) as cam:
        cam.start()
        frame = cam.read_frame(timeout_s=0.5, complete_only=True)
        assert cam.incomplete_frame_count == 2
        assert frame.shape == (32, 48)
        np.testing.assert_array_equal(frame.data, good)

    cap_empty = _fake_usb.FakeVideoCapture(width=48, height=32, frames=[])
    with usb_camera.OpenCVUsbCamera(0, capture_factory=lambda s, a: cap_empty) as cam:
        cam.start()
        t0 = time.perf_counter()
        with pytest.raises(base.CameraTimeoutError):
            cam.read_frame(timeout_s=0.05, complete_only=True)
        assert time.perf_counter() - t0 >= 0.04
        assert cam.incomplete_frame_count >= 1

        with pytest.raises(ValueError, match="finite"):
            cam.read_frame(timeout_s=np.nan)


def test_open_failure_releases_handle() -> None:
    closed_cap = _fake_usb.FakeVideoCapture(opened=False)
    with pytest.raises(base.CameraNotFoundError):
        usb_camera.OpenCVUsbCamera(0, capture_factory=lambda s, a: closed_cap).open()
    assert closed_cap.released


def test_discover_usb_cameras() -> None:
    caps_by_idx = {
        0: _fake_usb.FakeVideoCapture(
            opened=True, frames=[(True, np.zeros((16, 16), dtype=np.uint8))]
        ),
        1: _fake_usb.FakeVideoCapture(opened=False),
        2: _fake_usb.FakeVideoCapture(
            opened=True, frames=[(True, np.zeros((16, 16), dtype=np.uint8))]
        ),
    }

    def disc_factory(src: int | str, api: int) -> _fake_usb.FakeVideoCapture:
        _ = api
        assert isinstance(src, int)
        return caps_by_idx.get(src, _fake_usb.FakeVideoCapture(opened=False))

    found = usb_camera.discover_usb_cameras(max_index=4, capture_factory=disc_factory)
    assert [c.camera_id for c in found] == ["usb:0", "usb:2"]
    assert all(c.released for c in caps_by_idx.values())


@pytest.mark.parametrize(
    ("platform", "expected_backend"),
    [
        ("win32", cv2.CAP_DSHOW),
        ("linux", cv2.CAP_ANY),
        ("darwin", cv2.CAP_ANY),
    ],
)
def test_default_opencv_backend(platform: str, expected_backend: int) -> None:
    assert usb_camera.default_opencv_backend(platform=platform) == expected_backend
