"""Unit tests for ``frheed.cameras.spinnaker_c.defs``."""

import pathlib

import pytest

from frheed.cameras import base
from frheed.cameras.spinnaker_c import defs
from frheed.core import models


class TestSpinEnumsAndAccessMode:
    def test_abi_enum_values_match_headers(self) -> None:
        assert defs.SpinError.SUCCESS == 0
        assert defs.SpinError.TIMEOUT == -1011
        assert defs.SpinError.BUFFER_TOO_SMALL == -1016
        assert defs.SpinError.GENICAM_OUT_OF_RANGE == -2002
        assert defs.SpinNodeType.INTEGER == 2
        assert defs.SpinNodeType.BOOLEAN == 3
        assert defs.SpinNodeType.FLOAT == 4
        assert defs.SpinNodeType.COMMAND == 5
        assert defs.SpinNodeType.STRING == 6
        assert defs.SpinNodeType.ENUMERATION == 8
        assert defs.SpinNodeType.UNKNOWN == -1
        assert defs.SpinAccessMode.NI == 0
        assert defs.SpinAccessMode.RW == 4

    @pytest.mark.parametrize(
        ("spin_mode", "expected"),
        [
            (defs.SpinAccessMode.RO, models.CameraAccessMode.READ_ONLY),
            (defs.SpinAccessMode.RW, models.CameraAccessMode.READ_WRITE),
            (defs.SpinAccessMode.WO, models.CameraAccessMode.WRITE_ONLY),
            (defs.SpinAccessMode.NI, models.CameraAccessMode.NOT_IMPLEMENTED),
            (999, models.CameraAccessMode.NOT_AVAILABLE),
        ],
    )
    def test_to_camera_access_mode(
        self,
        spin_mode: defs.SpinAccessMode | int,
        expected: models.CameraAccessMode,
    ) -> None:
        assert defs.to_camera_access_mode(spin_mode) is expected

    def test_prototype_and_pixel_tables_are_consistent(self) -> None:
        assert "spinSystemGetInstance" in defs.FUNCTION_PROTOTYPES
        assert "spinCameraGetNextImageEx" in defs.FUNCTION_PROTOTYPES
        assert "spinNodeMapGetNode" in defs.FUNCTION_PROTOTYPES
        assert "spinCommandExecute" in defs.FUNCTION_PROTOTYPES
        for pixel_name in defs.UNPACKED_PIXEL_SPECS:
            assert pixel_name in defs.PIXEL_FORMAT_ENUM_TO_NAME.values()


class TestSpinnakerLibraryLocator:
    def test_env_override_locator(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_dll = tmp_path / "SpinnakerC_v140.dll"
        fake_dll.write_bytes(b"MZ")
        monkeypatch.setenv("SPINNAKER_C_DLL", str(fake_dll))
        assert defs.find_spinnaker_c_library() == fake_dll

        monkeypatch.setenv("SPINNAKER_C_DLL", str(tmp_path / "missing.dll"))
        with pytest.raises(base.CameraError, match="missing file"):
            defs.find_spinnaker_c_library()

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
            defs.find_spinnaker_c_library(platform="win32")

        release_dll = bin_dir / "SpinnakerC_v140.dll"
        release_dll.write_bytes(b"release")
        assert defs.find_spinnaker_c_library(platform="win32") == release_dll

    def test_unsupported_platform_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("SPINNAKER_C_DLL", raising=False)
        with pytest.raises(base.CameraError, match="Unsupported platform"):
            defs.find_spinnaker_c_library(platform="freebsd14")
