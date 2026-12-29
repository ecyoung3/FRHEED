"""Unit tests for ``frheed.cameras.spinnaker`` (``SpinnakerCamera`` and discovery)."""

import numpy as np
import pytest

from frheed.cameras import base, spinnaker, spinnaker_c

from . import _fake_spinnaker


@pytest.mark.parametrize(
    ("ip_int", "expected"),
    [
        ((192 << 24) | (168 << 16) | (1 << 8) | 42, "192.168.1.42"),
        ((169 << 24) | (254 << 16) | (12 << 8) | 34, "169.254.12.34"),
        (((192 << 24) | (168 << 16) | (0 << 8) | 10) - (1 << 32), "192.168.0.10"),
    ],
)
def test_format_ipv4(ip_int: int, expected: str) -> None:
    assert spinnaker.format_ipv4(ip_int) == expected


def test_discover_spinnaker_cameras_does_not_init_and_leaks_zero_handles() -> None:
    gige_ip = (169 << 24) | (254 << 16) | (1 << 8) | 55
    gige = _fake_spinnaker.FakeCameraDevice(
        serial="24080001",
        vendor="FLIR",
        model="BFS-PGE-31S4M",
        display_name="FLIR BFS-PGE-31S4M",
        interface_type="GigEVision",
        ip_int=gige_ip,
        access_status="ReadWrite",
    )
    usb3 = _fake_spinnaker.FakeCameraDevice(
        serial="24080002",
        vendor="FLIR",
        model="BFS-U3-16S2M",
        display_name="FLIR BFS-U3-16S2M",
        interface_type="USB3Vision",
        ip_int=0,
        access_status="ReadWrite",
    )
    fake = _fake_spinnaker.FakeSpinnakerCDLL([gige, usb3])
    lib = spinnaker_c.SpinnakerCLib(lib=fake)

    infos = spinnaker.discover_spinnaker_cameras(lib=lib)
    assert len(infos) == 2

    assert infos[0].camera_id == "spinnaker:24080001"
    assert infos[0].backend == "spinnaker"
    assert infos[0].serial == "24080001"
    assert infos[0].interface_type == "GigEVision"
    assert infos[0].ip_address == "169.254.1.55"

    assert infos[1].camera_id == "spinnaker:24080002"
    assert infos[1].interface_type == "USB3Vision"
    assert infos[1].ip_address is None

    assert gige.init_count == 0
    assert usb3.init_count == 0
    assert not fake.active_systems
    assert not fake.active_camera_lists
    assert not fake.active_camera_handles


def test_spinnaker_camera_protocol_lifecycle_and_acquisition() -> None:
    dev = _fake_spinnaker.FakeCameraDevice(serial="24081234", width=64, height=48)
    frame1 = np.full((48, 64), 123, dtype=np.uint8)
    frame2 = np.full((48, 64), 4096, dtype=np.uint16)
    dev.frames.append(
        _fake_spinnaker.FakeImage(
            data=frame1.copy(),
            pixel_format_name="Mono8",
            frame_id=101,
            timestamp_ns=1_000_000_000,
        )
    )
    dev.frames.append(
        _fake_spinnaker.FakeImage(
            data=frame2.copy(),
            pixel_format_name="Mono16",
            pixel_format_enum=spinnaker_c.SpinPixelFormat.MONO16,
            frame_id=102,
            timestamp_ns=1_033_333_333,
        )
    )
    fake = _fake_spinnaker.FakeSpinnakerCDLL([dev])
    lib = spinnaker_c.SpinnakerCLib(lib=fake)

    cam = spinnaker.SpinnakerCamera("spinnaker:24081234", lib=lib)
    assert isinstance(cam, base.CameraSource)
    assert not cam.is_open
    assert not cam.is_streaming

    with cam:
        assert cam.is_open
        assert cam.info.serial == "24081234"
        assert cam.sensor_shape == (48, 64)

        cam.start()
        assert cam.is_streaming
        assert dev.cam_nodes["AcquisitionMode"].value == "Continuous"

        f1 = cam.read_frame(timeout_s=1.0)
        assert f1.shape == (48, 64)
        assert f1.bit_depth == 8
        assert f1.pixel_format == "Mono8"
        assert f1.frame_id == 101
        assert f1.hardware_timestamp_ns == 1_000_000_000
        assert f1.source_id == "spinnaker:24081234"
        np.testing.assert_array_equal(f1.data, frame1)

        f2 = cam.read_frame(timeout_s=1.0)
        assert f2.data.dtype == np.uint16
        assert f2.bit_depth == 16
        assert f2.pixel_format == "Mono16"
        assert f2.frame_id == 102
        assert f2.timestamp_s >= f1.timestamp_s
        np.testing.assert_array_equal(f2.data, frame2)

        assert len(fake.released_images) == 2
        assert not fake.active_images

        cam.stop()
        assert not cam.is_streaming

    assert not cam.is_open
    cam.close()
    assert dev.begin_acq_count == 1
    assert dev.end_acq_count == 1
    assert dev.init_count == 1
    assert dev.deinit_count == 1
    assert dev.release_count == 1
    assert not fake.active_systems
    assert not fake.active_camera_handles


def test_incomplete_frame_iterative_retry_and_release() -> None:
    dev = _fake_spinnaker.FakeCameraDevice(serial="24081234")
    for idx in range(3):
        dev.frames.append(
            _fake_spinnaker.FakeImage(
                data=np.zeros((48, 64), dtype=np.uint8),
                frame_id=idx + 1,
                incomplete=True,
            )
        )
    good = np.full((48, 64), 77, dtype=np.uint8)
    dev.frames.append(_fake_spinnaker.FakeImage(data=good.copy(), frame_id=4, incomplete=False))

    fake = _fake_spinnaker.FakeSpinnakerCDLL([dev])
    lib = spinnaker_c.SpinnakerCLib(lib=fake)

    with spinnaker.SpinnakerCamera(0, lib=lib) as cam:
        cam.start()
        frame = cam.read_frame(timeout_s=1.0, complete_only=True)
        assert frame.frame_id == 4
        np.testing.assert_array_equal(frame.data, good)
        assert cam.incomplete_frame_count == 3
        assert len(fake.released_images) == 4
        assert not fake.active_images


def test_incomplete_frame_allowed_when_complete_only_false() -> None:
    dev = _fake_spinnaker.FakeCameraDevice(serial="24081234")
    partial = np.full((48, 64), 19, dtype=np.uint8)
    dev.frames.append(_fake_spinnaker.FakeImage(data=partial.copy(), frame_id=7, incomplete=True))
    fake = _fake_spinnaker.FakeSpinnakerCDLL([dev])
    lib = spinnaker_c.SpinnakerCLib(lib=fake)

    with spinnaker.SpinnakerCamera(0, lib=lib) as cam:
        cam.start()
        frame = cam.read_frame(timeout_s=1.0, complete_only=False)
        assert frame.frame_id == 7
        assert cam.incomplete_frame_count == 1
        np.testing.assert_array_equal(frame.data, partial)
        assert not fake.active_images


def test_too_many_incomplete_frames_raises_timeout_and_releases_all() -> None:
    max_retries = spinnaker._MAX_INCOMPLETE_RETRIES
    dev = _fake_spinnaker.FakeCameraDevice(serial="24081234")
    for idx in range(max_retries + 5):
        dev.frames.append(
            _fake_spinnaker.FakeImage(
                data=np.zeros((48, 64), dtype=np.uint8),
                frame_id=idx + 1,
                incomplete=True,
            )
        )
    fake = _fake_spinnaker.FakeSpinnakerCDLL([dev])
    lib = spinnaker_c.SpinnakerCLib(lib=fake)

    with spinnaker.SpinnakerCamera(0, lib=lib) as cam:
        cam.start()
        with pytest.raises(base.CameraTimeoutError, match="incomplete"):
            cam.read_frame(timeout_s=5.0, complete_only=True)
        assert cam.incomplete_frame_count == max_retries
        assert len(fake.released_images) == max_retries
        assert not fake.active_images


def test_image_buffer_always_released_even_on_decode_exception() -> None:
    dev = _fake_spinnaker.FakeCameraDevice(serial="24081234")
    dev.frames.append(_fake_spinnaker.FakeImage(data=np.zeros((48, 64), dtype=np.uint8)))
    fake = _fake_spinnaker.FakeSpinnakerCDLL([dev])
    fake.error_overrides["spinImageGetData"] = (
        spinnaker_c.SpinError.INVALID_BUFFER,
        "corrupt buffer",
    )
    lib = spinnaker_c.SpinnakerCLib(lib=fake)

    with spinnaker.SpinnakerCamera(0, lib=lib) as cam:
        cam.start()
        with pytest.raises(base.CameraError, match="corrupt buffer"):
            cam.read_frame(timeout_s=1.0)
        assert len(fake.released_images) == 1
        assert not fake.active_images


@pytest.mark.parametrize(
    ("devices", "selector", "match"),
    [
        ([], 0, "No Spinnaker cameras"),
        (["24081234"], 3, "out of range"),
        (["24081234"], "MISSING-SERIAL", "not found"),
    ],
)
def test_open_not_found_cleans_up_handles(
    devices: list[str],
    selector: int | str,
    match: str,
) -> None:
    fake = _fake_spinnaker.FakeSpinnakerCDLL(
        [_fake_spinnaker.FakeCameraDevice(serial=s) for s in devices]
    )
    lib = spinnaker_c.SpinnakerCLib(lib=fake)
    with pytest.raises(base.CameraNotFoundError, match=match):
        spinnaker.SpinnakerCamera(selector, lib=lib).open()
    assert not fake.active_systems
    assert not fake.active_camera_lists


def test_timeout_and_init_failure_cleanup() -> None:
    dev = _fake_spinnaker.FakeCameraDevice(serial="24081234")
    fake = _fake_spinnaker.FakeSpinnakerCDLL([dev])
    lib = spinnaker_c.SpinnakerCLib(lib=fake)

    with spinnaker.SpinnakerCamera(0, lib=lib) as cam:
        cam.start()
        with pytest.raises(base.CameraTimeoutError):
            cam.read_frame(timeout_s=0.1)

    fake_fail_init = _fake_spinnaker.FakeSpinnakerCDLL(
        [_fake_spinnaker.FakeCameraDevice(serial="24081234")]
    )
    fake_fail_init.error_overrides["spinCameraInit"] = (
        spinnaker_c.SpinError.ACCESS_DENIED,
        "in use",
    )
    with pytest.raises(base.CameraError, match="in use"):
        spinnaker.SpinnakerCamera(0, lib=spinnaker_c.SpinnakerCLib(lib=fake_fail_init)).open()
    assert not fake_fail_init.active_systems
    assert not fake_fail_init.active_camera_handles


@pytest.mark.parametrize(
    ("param_name", "new_value"),
    [
        ("ExposureTime", 5000.0),
        ("AcquisitionFrameRateEnable", False),
        ("DeviceUserID", "MBE-Chamber-2"),
        ("PixelFormat", "Mono16"),
    ],
)
def test_nodemap_parameter_roundtrip(
    param_name: str,
    new_value: base.CameraParameterValue,
) -> None:
    dev = _fake_spinnaker.FakeCameraDevice(serial="24081234")
    lib = spinnaker_c.SpinnakerCLib(lib=_fake_spinnaker.FakeSpinnakerCDLL([dev]))

    with spinnaker.SpinnakerCamera(0, lib=lib) as cam:
        cam.set_parameter(param_name, new_value)
        actual = cam.get_parameter(param_name)
        if isinstance(new_value, float):
            assert actual == pytest.approx(new_value)
        else:
            assert actual == new_value


@pytest.mark.parametrize(
    ("param_name", "bad_value", "match"),
    [
        ("ExposureTime", True, "requires float/int"),
        ("Width", 128, "not writable"),
    ],
)
def test_nodemap_set_parameter_errors(
    param_name: str,
    bad_value: base.CameraParameterValue,
    match: str,
) -> None:
    dev = _fake_spinnaker.FakeCameraDevice(serial="24081234")
    lib = spinnaker_c.SpinnakerCLib(lib=_fake_spinnaker.FakeSpinnakerCDLL([dev]))

    with (
        spinnaker.SpinnakerCamera(0, lib=lib) as cam,
        pytest.raises(base.CameraParameterError, match=match),
    ):
        cam.set_parameter(param_name, bad_value)


def test_nodemap_listing_commands_and_gui_curated_maps() -> None:
    dev = _fake_spinnaker.FakeCameraDevice(serial="24081234")
    lib = spinnaker_c.SpinnakerCLib(lib=_fake_spinnaker.FakeSpinnakerCDLL([dev]))

    with spinnaker.SpinnakerCamera(0, lib=lib) as cam:
        params = {p.name: p for p in cam.list_parameters()}
        assert "Root" not in params
        assert "NotImplNode" not in params
        assert "ExposureTime" in params
        assert params["ExposureTime"].unit == "us"
        assert params["ExposureTime"].min_value == pytest.approx(10.0)
        assert params["PixelFormat"].choices == ("Mono8", "Mono16", "Mono12p")
        assert params["DeviceReset"].value_type is base.CameraParameterType.COMMAND

        cam.execute_command("DeviceReset")
        assert dev.cam_nodes["DeviceReset"].executed_count == 1

        with pytest.raises(base.CameraParameterError, match="not found"):
            cam.get_parameter("NonExistentNode")
        with pytest.raises(base.CameraParameterError, match="not a command"):
            cam.execute_command("ExposureTime")

    assert "ExposureTime" in spinnaker.GUI_SETTINGS
    assert "PixelFormat" in spinnaker.GUI_INFO
    assert "DeviceReset" in spinnaker.GUI_FUNCTIONS


def test_command_node_get_set_raises_command_guidance_and_bool_index_rejected() -> None:
    with pytest.raises(TypeError, match="not bool"):
        spinnaker.SpinnakerCamera(True)

    dev = _fake_spinnaker.FakeCameraDevice(serial="24081234")
    lib = spinnaker_c.SpinnakerCLib(lib=_fake_spinnaker.FakeSpinnakerCDLL([dev]))
    with spinnaker.SpinnakerCamera(0, lib=lib) as cam:
        with pytest.raises(base.CameraParameterError, match="execute_command"):
            cam.get_parameter("DeviceReset")
        with pytest.raises(base.CameraParameterError, match="execute_command"):
            cam.set_parameter("DeviceReset", 1)
        cam.set_parameter("BinningHorizontal", 2)
        assert cam.get_parameter("BinningHorizontal") == 2


def test_open_keyboard_interrupt_cleans_up_and_discovery_skips_bad_camera() -> None:
    dev1 = _fake_spinnaker.FakeCameraDevice(serial="24080001")
    dev2 = _fake_spinnaker.FakeCameraDevice(serial="24080002")
    fake = _fake_spinnaker.FakeSpinnakerCDLL([dev1, dev2])

    # Simulate KeyboardInterrupt during spinCameraInit -> must clean up system & camera handles
    def raise_interrupt(_h_cam: object) -> int:
        raise KeyboardInterrupt

    fake.spinCameraInit = raise_interrupt  # type: ignore[method-assign]
    lib = spinnaker_c.SpinnakerCLib(lib=fake)
    with pytest.raises(KeyboardInterrupt):
        spinnaker.SpinnakerCamera(0, lib=lib).open()
    assert not fake.active_systems
    assert not fake.active_camera_lists
    assert not fake.active_camera_handles

    # Simulate one inaccessible camera during discovery -> healthy second camera still returned
    fake_disc = _fake_spinnaker.FakeSpinnakerCDLL([dev1, dev2])
    orig_get_tl = fake_disc.spinCameraGetTLDeviceNodeMap
    calls = 0

    def fail_first_tl(h_cam: object, ph_nm: object) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            return fake_disc._fail(spinnaker_c.SpinError.ACCESS_DENIED, "busy")
        return orig_get_tl(h_cam, ph_nm)

    fake_disc.spinCameraGetTLDeviceNodeMap = fail_first_tl  # type: ignore[method-assign]
    infos = spinnaker.discover_spinnaker_cameras(lib=spinnaker_c.SpinnakerCLib(lib=fake_disc))
    assert [i.serial for i in infos] == ["24080002"]
    assert not fake_disc.active_systems
    assert not fake_disc.active_camera_handles


def test_close_resets_sensor_shape_and_non_finite_timeout_rejected() -> None:
    dev = _fake_spinnaker.FakeCameraDevice(serial="24081234", width=64, height=48)
    fake = _fake_spinnaker.FakeSpinnakerCDLL([dev])
    lib = spinnaker_c.SpinnakerCLib(lib=fake)
    cam = spinnaker.SpinnakerCamera(0, lib=lib)
    cam.open()
    cam.start()
    assert cam.sensor_shape == (48, 64)
    with pytest.raises(ValueError, match="finite"):
        cam.read_frame(timeout_s=np.nan)
    with pytest.raises(ValueError, match="finite"):
        cam.read_frame(timeout_s=np.inf)
    cam.close()
    assert cam.sensor_shape == (0, 0)
    assert not fake.active_systems
    assert not fake.active_camera_handles
