"""Unit tests for ``frheed.cameras.discovery``."""

import numpy as np
import pytest

from frheed.cameras import base, discovery, spinnaker_c

from . import _fake_spinnaker, _fake_usb


def test_discover_cameras_combines_enabled_backends() -> None:
    fake_spin = _fake_spinnaker.FakeSpinnakerCDLL(
        [_fake_spinnaker.FakeCameraDevice(serial="24089999")]
    )
    spin_lib = spinnaker_c.SpinnakerCLib(lib=fake_spin)

    def usb_factory(src: int | str, api: int) -> _fake_usb.FakeVideoCapture:
        _ = api
        if src == 0:
            return _fake_usb.FakeVideoCapture(
                opened=True, frames=[(True, np.zeros((16, 16), dtype=np.uint8))]
            )
        return _fake_usb.FakeVideoCapture(opened=False)

    found = discovery.discover_cameras(
        include_spinnaker=True,
        include_usb=True,
        include_synthetic=True,
        spinnaker_lib=spin_lib,
        usb_max_index=2,
        usb_capture_factory=usb_factory,
    )
    assert [c.backend for c in found] == ["spinnaker", "usb", "synthetic"]
    assert found[0].camera_id == "spinnaker:24089999"
    assert found[1].camera_id == "usb:0"
    assert found[2].camera_id == "synthetic:rheed0"


def test_discover_cameras_gracefully_handles_backend_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_spinnaker(*args: object, **kwargs: object) -> list[object]:
        raise base.CameraError("Spinnaker C DLL not installed")

    def fail_usb(*args: object, **kwargs: object) -> list[object]:
        raise OSError("USB video device subsystem unavailable")

    monkeypatch.setattr("frheed.cameras.spinnaker.discover_spinnaker_cameras", fail_spinnaker)
    monkeypatch.setattr("frheed.cameras.usb_camera.discover_usb_cameras", fail_usb)

    assert (
        discovery.discover_cameras(
            include_spinnaker=True, include_usb=True, include_synthetic=False
        )
        == []
    )

    only_synth = discovery.discover_cameras(
        include_spinnaker=True, include_usb=True, include_synthetic=True
    )
    assert len(only_synth) == 1
    assert only_synth[0].backend == "synthetic"
