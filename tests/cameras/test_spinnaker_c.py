"""Unit tests for ``frheed.cameras.spinnaker_c`` and ``FpsTracker``."""

import pathlib
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from frheed.cameras import base, spinnaker_c
from frheed.core import models

from . import _fake_spinnaker


class TestFpsTracker:
    def test_exact_fps_subsecond_window_no_max_dt_1_bug(self) -> None:
        tracker = base.FpsTracker()
        assert tracker.fps == 0
        tracker.tick(10.0)
        assert tracker.fps == 0
        # 10 frames at 100 Hz (total dt = 0.09 s < 1.0 s)
        for i in range(1, 10):
            tracker.tick(10.0 + i * 0.01)
        assert tracker.sample_count == 10
        assert tracker.fps == pytest.approx(100.0, rel=1e-6)

    def test_sliding_window_and_reset(self) -> None:
        tracker = base.FpsTracker(window_size=5)
        for i in range(10):
            tracker.tick(i * 0.05)  # 20 Hz
        assert tracker.sample_count == 5
        assert tracker.fps == pytest.approx(20.0, rel=1e-6)
        tracker.reset()
        assert tracker.sample_count == 0
        assert tracker.fps == 0

    def test_non_increasing_timestamps_returns_zero(self) -> None:
        tracker = base.FpsTracker(window_size=10)
        tracker.tick(5.0)
        tracker.tick(5.0)
        assert tracker.fps == 0

    def test_nan_timestamp_rejected(self) -> None:
        tracker = base.FpsTracker()
        with pytest.raises(ValueError, match="finite"):
            tracker.tick(np.nan)

    def test_invalid_window_size_raises(self) -> None:
        with pytest.raises(ValueError, match="window_size"):
            base.FpsTracker(window_size=1)


class TestSpinEnumsAndLocator:
    def test_abi_enum_values_match_headers(self) -> None:
        assert spinnaker_c.SpinError.SUCCESS == 0
        assert spinnaker_c.SpinError.TIMEOUT == -1011
        assert spinnaker_c.SpinError.BUFFER_TOO_SMALL == -1016
        assert spinnaker_c.SpinError.GENICAM_OUT_OF_RANGE == -2002
        assert spinnaker_c.SpinNodeType.INTEGER == 2
        assert spinnaker_c.SpinNodeType.BOOLEAN == 3
        assert spinnaker_c.SpinNodeType.FLOAT == 4
        assert spinnaker_c.SpinNodeType.COMMAND == 5
        assert spinnaker_c.SpinNodeType.STRING == 6
        assert spinnaker_c.SpinNodeType.ENUMERATION == 8
        assert spinnaker_c.SpinNodeType.UNKNOWN == -1
        assert spinnaker_c.SpinAccessMode.NI == 0
        assert spinnaker_c.SpinAccessMode.RW == 4

    @pytest.mark.parametrize(
        ("spin_mode", "expected"),
        [
            (spinnaker_c.SpinAccessMode.RO, models.CameraAccessMode.READ_ONLY),
            (spinnaker_c.SpinAccessMode.RW, models.CameraAccessMode.READ_WRITE),
            (spinnaker_c.SpinAccessMode.WO, models.CameraAccessMode.WRITE_ONLY),
            (spinnaker_c.SpinAccessMode.NI, models.CameraAccessMode.NOT_IMPLEMENTED),
            (999, models.CameraAccessMode.NOT_AVAILABLE),
        ],
    )
    def test_to_camera_access_mode(
        self,
        spin_mode: spinnaker_c.SpinAccessMode | int,
        expected: models.CameraAccessMode,
    ) -> None:
        assert spinnaker_c.to_camera_access_mode(spin_mode) is expected

    def test_env_override_locator(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_dll = tmp_path / "SpinnakerC_v140.dll"
        fake_dll.write_bytes(b"MZ")
        monkeypatch.setenv("SPINNAKER_C_DLL", str(fake_dll))
        assert spinnaker_c.find_spinnaker_c_library() == fake_dll

        monkeypatch.setenv("SPINNAKER_C_DLL", str(tmp_path / "missing.dll"))
        with pytest.raises(base.CameraError, match="missing file"):
            spinnaker_c.find_spinnaker_c_library()

    def test_windows_locator_prefers_release_never_debug(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("SPINNAKER_C_DLL", raising=False)
        monkeypatch.setenv("PROGRAMFILES", str(tmp_path))
        bin_dir = tmp_path / "Teledyne" / "Spinnaker" / "bin64" / "vs2015"
        bin_dir.mkdir(parents=True)
        debug_dll = bin_dir / "SpinnakerCd_v140.dll"
        debug_dll.write_bytes(b"debug")

        with pytest.raises(base.CameraError, match="not found"):
            spinnaker_c.find_spinnaker_c_library(platform="win32")

        release_dll = bin_dir / "SpinnakerC_v140.dll"
        release_dll.write_bytes(b"release")
        assert spinnaker_c.find_spinnaker_c_library(platform="win32") == release_dll


class TestSpinnakerCLibOperations:
    @pytest.mark.parametrize(
        ("spin_error", "msg", "op", "exc_type"),
        [
            (
                spinnaker_c.SpinError.TIMEOUT,
                "frame grab timed out",
                "grab",
                base.CameraTimeoutError,
            ),
            (
                spinnaker_c.SpinError.GENICAM_OUT_OF_RANGE,
                "exposure too large",
                "set_exposure",
                base.CameraParameterError,
            ),
            (
                spinnaker_c.SpinError.INVALID_CAMERA,
                "disconnected",
                "open",
                base.CameraNotFoundError,
            ),
            (spinnaker_c.SpinError.IO, "bus reset", "read", base.CameraError),
        ],
    )
    def test_check_error_maps_exceptions_with_last_message(
        self,
        spin_error: spinnaker_c.SpinError,
        msg: str,
        op: str,
        exc_type: type[base.CameraError],
    ) -> None:
        fake = _fake_spinnaker.FakeSpinnakerCDLL()
        lib = spinnaker_c.SpinnakerCLib(lib=fake)

        fake._fail(spin_error, msg)
        with pytest.raises(exc_type, match=msg):
            lib.check_error(spin_error, op)

    def test_string_buffer_too_small_retries_cleanly(self) -> None:
        long_desc = "X" * 700
        dev = _fake_spinnaker.FakeCameraDevice(serial="12345")
        dev.cam_nodes["ExposureTime"] = _fake_spinnaker.FakeNode(
            "ExposureTime",
            spinnaker_c.SpinNodeType.FLOAT,
            spinnaker_c.SpinAccessMode.RW,
            5000.0,
            description=long_desc,
        )
        fake = _fake_spinnaker.FakeSpinnakerCDLL([dev])
        lib = spinnaker_c.SpinnakerCLib(lib=fake)

        h_sys = lib.system_get_instance()
        h_list = lib.camera_list_create_empty()
        lib.system_get_cameras(h_sys, h_list)
        h_cam = lib.camera_list_get(h_list, 0)
        lib.camera_init(h_cam)
        h_nm = lib.camera_get_node_map(h_cam)
        h_node = lib.node_map_get_node(h_nm, "ExposureTime")
        assert h_node is not None

        assert lib.node_get_description(h_node) == long_desc

        lib.node_map_release_node(h_nm, h_node)
        lib.camera_deinit(h_cam)
        lib.camera_release(h_cam)
        lib.camera_list_clear(h_list)
        lib.camera_list_destroy(h_list)
        lib.system_release_instance(h_sys)

    def test_genapi_typed_node_helpers(self) -> None:
        dev = _fake_spinnaker.FakeCameraDevice(serial="55555")
        fake = _fake_spinnaker.FakeSpinnakerCDLL([dev])
        lib = spinnaker_c.SpinnakerCLib(lib=fake)

        h_sys = lib.system_get_instance()
        h_list = lib.camera_list_create_empty()
        lib.system_get_cameras(h_sys, h_list)
        h_cam = lib.camera_list_get(h_list, 0)
        lib.camera_init(h_cam)
        h_nm = lib.camera_get_node_map(h_cam)

        handles = []
        try:
            # Float
            h_exp = lib.node_map_get_node(h_nm, "ExposureTime")
            assert h_exp is not None
            handles.append(h_exp)
            assert lib.float_get_value(h_exp) == pytest.approx(10000.0)
            assert lib.float_get_min(h_exp) == pytest.approx(10.0)
            assert lib.float_get_max(h_exp) == pytest.approx(1_000_000.0)
            assert lib.float_get_unit(h_exp) == "us"
            lib.float_set_value(h_exp, 2500.5)
            assert lib.float_get_value(h_exp) == pytest.approx(2500.5)

            # Integer
            h_w = lib.node_map_get_node(h_nm, "Width")
            assert h_w is not None
            handles.append(h_w)
            assert lib.integer_get_value(h_w) == 64
            assert lib.integer_get_min(h_w) == 16
            assert lib.integer_get_max(h_w) == 2048
            assert lib.integer_get_inc(h_w) == 4

            # Boolean
            h_en = lib.node_map_get_node(h_nm, "AcquisitionFrameRateEnable")
            assert h_en is not None
            handles.append(h_en)
            assert lib.boolean_get_value(h_en) is True
            lib.boolean_set_value(h_en, value=False)
            assert lib.boolean_get_value(h_en) is False

            # String
            h_uid = lib.node_map_get_node(h_nm, "DeviceUserID")
            assert h_uid is not None
            handles.append(h_uid)
            assert lib.string_get_value(h_uid) == "RHEED-Main"
            lib.string_set_value(h_uid, "Chamber-A")
            assert lib.string_get_value(h_uid) == "Chamber-A"

            # Enumeration (skips unavailable entries)
            h_mode = lib.node_map_get_node(h_nm, "AcquisitionMode")
            assert h_mode is not None
            handles.append(h_mode)
            assert lib.enumeration_get_current_symbolic(h_mode) == "SingleFrame"
            assert lib.enumeration_get_choices(h_mode) == (
                "Continuous",
                "SingleFrame",
                "MultiFrame",
            )
            lib.enumeration_set_by_name(h_mode, "Continuous")
            assert lib.enumeration_get_current_symbolic(h_mode) == "Continuous"
            with pytest.raises(base.CameraParameterError, match="not available"):
                lib.enumeration_set_by_name(h_mode, "UnavailableMode")
            with pytest.raises(base.CameraParameterError, match="not found"):
                lib.enumeration_set_by_name(h_mode, "DoesNotExist")

            # Command
            h_cmd = lib.node_map_get_node(h_nm, "DeviceReset")
            assert h_cmd is not None
            handles.append(h_cmd)
            lib.command_execute(h_cmd)
            assert lib.command_is_done(h_cmd) is True
            assert dev.cam_nodes["DeviceReset"].executed_count == 1

            # Library version
            assert lib.system_get_library_version(h_sys) == _fake_spinnaker.FAKE_LIBRARY_VERSION
        finally:
            for handle in handles:
                lib.node_map_release_node(h_nm, handle)
            lib.camera_deinit(h_cam)
            lib.camera_release(h_cam)
            lib.camera_list_clear(h_list)
            lib.camera_list_destroy(h_list)
            lib.system_release_instance(h_sys)

        assert not fake.active_nodes
        assert not fake.active_enum_entries


class TestSpinnakerPixelFormats:
    def _decode_fake_image(
        self, img: _fake_spinnaker.FakeImage
    ) -> tuple[npt.NDArray[np.uint8 | np.uint16], int, str]:
        dev = _fake_spinnaker.FakeCameraDevice(serial="999")
        dev.frames.append(img)
        fake = _fake_spinnaker.FakeSpinnakerCDLL([dev])
        lib = spinnaker_c.SpinnakerCLib(lib=fake)

        h_sys = lib.system_get_instance()
        h_list = lib.camera_list_create_empty()
        lib.system_get_cameras(h_sys, h_list)
        h_cam = lib.camera_list_get(h_list, 0)
        lib.camera_init(h_cam)
        lib.camera_begin_acquisition(h_cam)
        h_img = lib.camera_get_next_image_ex(h_cam, 1000)
        try:
            arr, bit_depth, pf = lib.image_to_array(h_img)
        finally:
            lib.image_release(h_img)
            lib.camera_end_acquisition(h_cam)
            lib.camera_deinit(h_cam)
            lib.camera_release(h_cam)
            lib.camera_list_clear(h_list)
            lib.camera_list_destroy(h_list)
            lib.system_release_instance(h_sys)
        return (arr, bit_depth, pf)

    def test_mono8_and_deep_copy_independence(self) -> None:
        expected = np.arange(48 * 64, dtype=np.uint8).reshape((48, 64))
        img = _fake_spinnaker.FakeImage(data=expected.copy(), pixel_format_name="Mono8")
        arr, bpp, pf = self._decode_fake_image(img)
        # Backing buffer was zeroed during spinImageRelease; arr must be untouched
        assert np.all(img.backing_array == 0)
        assert arr.dtype == np.uint8
        assert arr.shape == (48, 64)
        assert bpp == 8
        assert pf == "Mono8"
        np.testing.assert_array_equal(arr, expected)

    @pytest.mark.parametrize(
        ("pixel_format_name", "pixel_format_enum", "shift_bits", "expected_bpp"),
        [
            ("Mono16", spinnaker_c.SpinPixelFormat.MONO16, 0, 16),
            ("Mono12", spinnaker_c.SpinPixelFormat.MONO12, 4, 12),
        ],
    )
    def test_mono16_and_mono12_unpacked(
        self,
        pixel_format_name: str,
        pixel_format_enum: spinnaker_c.SpinPixelFormat,
        shift_bits: int,
        expected_bpp: int,
    ) -> None:
        base_img = np.linspace(0, 65535, 32 * 40, dtype=np.uint16).reshape((32, 40))
        expected = (base_img >> shift_bits).astype(np.uint16)
        img = _fake_spinnaker.FakeImage(
            data=expected.copy(),
            pixel_format_name=pixel_format_name,
            pixel_format_enum=pixel_format_enum,
        )
        arr, bpp, pf = self._decode_fake_image(img)
        assert arr.dtype == np.uint16
        assert bpp == expected_bpp
        assert pf == pixel_format_name
        np.testing.assert_array_equal(arr, expected)

    def test_rgb8_and_strided_mono8(self) -> None:
        rgb = np.arange(12 * 16 * 3, dtype=np.uint8).reshape((12, 16, 3))
        img_rgb = _fake_spinnaker.FakeImage(
            data=rgb.copy(),
            pixel_format_name="RGB8",
            pixel_format_enum=spinnaker_c.SpinPixelFormat.RGB8,
            width=16,
            height=12,
        )
        arr_rgb, bpp, pf = self._decode_fake_image(img_rgb)
        assert arr_rgb.shape == (12, 16, 3)
        assert bpp == 8
        assert pf == "RGB8"
        np.testing.assert_array_equal(arr_rgb, rgb)

        # Strided Mono8: width=10, height=4, stride=16 (6 bytes padding per row)
        logical = np.arange(40, dtype=np.uint8).reshape((4, 10))
        padded = np.full((4, 16), 255, dtype=np.uint8)
        padded[:, :10] = logical
        img_strided = _fake_spinnaker.FakeImage(
            data=logical,
            raw_bytes=padded.ravel().copy(),
            pixel_format_name="Mono8",
            width=10,
            height=4,
            stride=16,
        )
        arr_s, bpp_s, _ = self._decode_fake_image(img_strided)
        assert bpp_s == 8
        assert arr_s.shape == (4, 10)
        np.testing.assert_array_equal(arr_s, logical)

    def test_packed_12bit_and_10bit_unpackers(self) -> None:
        # Mono12p: p0=0xABC (2748), p1=0xDEF (3567)
        raw12p = np.array([0xBC, 0xFA, 0xDE], dtype=np.uint8)
        out12p = spinnaker_c.unpack_mono12p(raw12p, 1, 2)
        assert out12p.dtype == np.uint16
        assert list(out12p.ravel()) == [0xABC, 0xDEF]

        # Mono12p odd width + 2D input flattening: 3 pixels -> 5 bytes
        raw12p_odd = np.array([[0xBC, 0xFA, 0xDE, 0x34, 0x01]], dtype=np.uint8)
        assert list(spinnaker_c.unpack_mono12p(raw12p_odd, 1, 3).ravel()) == [0xABC, 0xDEF, 0x134]

        # Mono12Packed (GigE): p0=0xABC, p1=0xDEF
        raw12g = np.array([0xAB, 0xFC, 0xDE], dtype=np.uint8)
        out12g = spinnaker_c.unpack_mono12_packed(raw12g, 1, 2)
        assert list(out12g.ravel()) == [0xABC, 0xDEF]

        # Mono10Packed (GigE): p0=0x2AB (b0=0xAA, b1_lo=0x03), p1=0x155 (b2=0x55, b1_hi=0x01)
        raw10g = np.array([0xAA, 0x13, 0x55], dtype=np.uint8)
        out10g = spinnaker_c.unpack_mono10_packed(raw10g, 1, 2)
        assert list(out10g.ravel()) == [0x2AB, 0x155]

        # Mono12p with row-padded stride (width=2 -> 3 packed bytes/row, padded to stride=8)
        row0 = np.array([0xBC, 0xFA, 0xDE], dtype=np.uint8)
        row1 = np.array([0x21, 0x65, 0x43], dtype=np.uint8)
        padded_packed = np.full((2, 8), 0xFF, dtype=np.uint8)
        padded_packed[0, :3] = row0
        padded_packed[1, :3] = row1
        img12p_strided = _fake_spinnaker.FakeImage(
            data=np.zeros((2, 2), dtype=np.uint16),
            raw_bytes=padded_packed.ravel().copy(),
            pixel_format_name="Mono12p",
            pixel_format_enum=spinnaker_c.SpinPixelFormat.MONO12P,
            width=2,
            height=2,
            stride=8,
        )
        arr12p, bpp12p, pf12p = self._decode_fake_image(img12p_strided)
        assert arr12p.dtype == np.uint16
        assert bpp12p == 12
        assert pf12p == "Mono12p"
        assert arr12p.tolist() == [[0xABC, 0xDEF], [0x521, 0x436]]

        # Mono10Packed through full image_to_array path
        img10g = _fake_spinnaker.FakeImage(
            data=np.zeros((1, 2), dtype=np.uint16),
            raw_bytes=raw10g.copy(),
            pixel_format_name="Mono10Packed",
            pixel_format_enum=spinnaker_c.SpinPixelFormat.MONO10_PACKED,
            width=2,
            height=1,
        )
        arr10g, bpp10g, pf10g = self._decode_fake_image(img10g)
        assert bpp10g == 10
        assert pf10g == "Mono10Packed"
        assert list(arr10g.ravel()) == [0x2AB, 0x155]

        # Mono10p: 4 pixels packed into 5 little-endian bytes + 1-pixel tail
        pixels = [0x123, 0x2AB, 0x3F0, 0x055]
        packed_int = pixels[0] | (pixels[1] << 10) | (pixels[2] << 20) | (pixels[3] << 30)
        raw10p = np.frombuffer(packed_int.to_bytes(5, "little"), dtype=np.uint8)
        out10p = spinnaker_c.unpack_mono10p(raw10p, 1, 4)
        assert list(out10p.ravel()) == pixels

    def test_bgra8_bayer_and_invalid_stride_checks(self) -> None:
        bgra = np.arange(4 * 6 * 4, dtype=np.uint8).reshape((4, 6, 4))
        img_bgra = _fake_spinnaker.FakeImage(
            data=bgra.copy(),
            pixel_format_name="BGRa8",
            pixel_format_enum=spinnaker_c.SpinPixelFormat.BGRA8,
            width=6,
            height=4,
        )
        arr_bgra, bpp_bgra, pf_bgra = self._decode_fake_image(img_bgra)
        assert arr_bgra.shape == (4, 6, 4)
        assert bpp_bgra == 8
        assert pf_bgra == "BGRa8"
        np.testing.assert_array_equal(arr_bgra, bgra)

        # Non-zero stride smaller than row_bytes must fail rather than silently clamp
        bad_stride = _fake_spinnaker.FakeImage(
            data=np.zeros((4, 10), dtype=np.uint8),
            pixel_format_name="Mono8",
            width=10,
            height=4,
            stride=6,
        )
        with pytest.raises(base.CameraError, match="Invalid stride"):
            self._decode_fake_image(bad_stride)

    def test_negative_index_and_int64_overflow_guards(self) -> None:
        fake = _fake_spinnaker.FakeSpinnakerCDLL()
        lib = spinnaker_c.SpinnakerCLib(lib=fake)
        h_sys = lib.system_get_instance()
        h_list = lib.camera_list_create_empty()
        lib.system_get_cameras(h_sys, h_list)
        try:
            with pytest.raises(base.CameraNotFoundError, match="non-negative"):
                lib.camera_list_get(h_list, -1)
            h_cam = lib.camera_list_get(h_list, 0)
            lib.camera_init(h_cam)
            h_nm = lib.camera_get_node_map(h_cam)
            try:
                with pytest.raises(base.CameraNotFoundError, match="non-negative"):
                    lib.node_map_get_node_by_index(h_nm, -1)
                h_node = lib.node_map_get_node(h_nm, "BinningHorizontal")
                assert h_node is not None
                try:
                    with pytest.raises(base.CameraParameterError, match="int64 range"):
                        lib.integer_set_value(h_node, 1 << 63)
                finally:
                    lib.node_map_release_node(h_nm, h_node)
            finally:
                lib.camera_deinit(h_cam)
                lib.camera_release(h_cam)
        finally:
            lib.camera_list_clear(h_list)
            lib.camera_list_destroy(h_list)
            lib.system_release_instance(h_sys)

    @pytest.mark.parametrize(
        ("img_kwargs", "match"),
        [
            ({"null_data_ptr": True}, "NULL data pointer"),
            ({"override_buffer_size": 10}, "buffer too small"),
        ],
    )
    def test_invalid_buffer_raises_camera_error(
        self, img_kwargs: dict[str, Any], match: str
    ) -> None:
        img = _fake_spinnaker.FakeImage(data=np.zeros((8, 8), dtype=np.uint8), **img_kwargs)
        with pytest.raises(base.CameraError, match=match):
            self._decode_fake_image(img)
