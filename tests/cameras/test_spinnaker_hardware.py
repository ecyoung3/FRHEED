"""Optional live hardware integration tests for connected Spinnaker cameras.

Skipped automatically when running ``pytest -m "not hardware"`` or when no
Spinnaker SDK / physical camera is connected.
"""

import itertools

import numpy as np
import pytest

from frheed.cameras import base, spinnaker

pytestmark = pytest.mark.hardware


def _require_live_camera_serial() -> str:
    try:
        cameras = spinnaker.discover_spinnaker_cameras()
    except base.CameraError as exc:
        pytest.skip(f"Spinnaker SDK unavailable: {exc}")
    if not cameras:
        pytest.skip("No physical Spinnaker cameras connected.")
    return cameras[0].serial or cameras[0].camera_id


def test_live_spinnaker_discovery_and_capture() -> None:
    serial = _require_live_camera_serial()

    with spinnaker.SpinnakerCamera(serial) as cam:
        assert cam.is_open
        height, width = cam.sensor_shape
        assert height > 0
        assert width > 0

        params = cam.list_parameters()
        param_names = {p.name for p in params}
        assert "ExposureTime" in param_names
        assert "PixelFormat" in param_names

        exposure = cam.get_parameter("ExposureTime")
        assert isinstance(exposure, float)
        assert exposure > 0

        cam.start()
        timestamps: list[float] = []
        for _ in range(5):
            frame = cam.read_frame(timeout_s=3.0, complete_only=True)
            assert frame.shape == (height, width)
            assert frame.data.dtype in (np.uint8, np.uint16)
            assert frame.bit_depth in (8, 10, 12, 14, 16)
            timestamps.append(frame.timestamp_s)

        assert all(b > a for a, b in itertools.pairwise(timestamps))
        assert cam.real_fps > 0
        cam.stop()

    assert not cam.is_open
