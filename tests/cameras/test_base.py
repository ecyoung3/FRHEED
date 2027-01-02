"""Unit tests for ``frheed.cameras.base`` (``FpsTracker``, enums, and exceptions)."""

import numpy as np
import pytest

from frheed.cameras import base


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

    @pytest.mark.parametrize("bad_ts", [np.nan, np.inf, -np.inf])
    def test_non_finite_timestamp_rejected(self, bad_ts: float) -> None:
        tracker = base.FpsTracker()
        with pytest.raises(ValueError, match="finite"):
            tracker.tick(bad_ts)

    def test_invalid_window_size_raises(self) -> None:
        with pytest.raises(ValueError, match="window_size"):
            base.FpsTracker(window_size=1)


def test_exception_hierarchy_and_parameter_types() -> None:
    assert issubclass(base.CameraTimeoutError, base.CameraError)
    assert issubclass(base.CameraNotFoundError, base.CameraError)
    assert issubclass(base.CameraParameterError, base.CameraError)
    assert {t.value for t in base.CameraParameterType} == {
        "float",
        "int",
        "bool",
        "str",
        "enum",
        "command",
    }
