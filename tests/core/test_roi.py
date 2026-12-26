"""Unit tests for ``frheed.core.roi``."""

import math
from collections.abc import Callable

import numpy as np
import pytest

from frheed.core import models, roi


def test_extract_rect_region_non_square_and_clamping() -> None:
    h, w = 120, 260
    rows = np.arange(h, dtype=np.float32)[:, None] * 1000.0
    cols = np.arange(w, dtype=np.float32)[None, :]
    grid = rows + cols

    rect = roi.RectRoi("r1", x1=200.0, y1=80.0, x2=150.0, y2=30.0)
    assert isinstance(rect, roi.RoiBase)
    region = roi.extract_rect_region(grid, rect)
    assert region.shape == (50, 50)
    assert region[0, 0] == pytest.approx(30 * 1000.0 + 150.0)

    region[0, 0] = -1.0
    assert grid[30, 150] == pytest.approx(30 * 1000.0 + 150.0)

    edge_roi = roi.RectRoi("r2", x1=-10.0, y1=100.0, x2=20.0, y2=150.0)
    clamped = roi.extract_rect_region(grid, edge_roi)
    assert clamped.shape == (20, 20)

    with pytest.raises(roi.RoiError):
        roi.extract_rect_region(grid, roi.RectRoi("oob", x1=300.0, y1=10.0, x2=350.0, y2=50.0))


def test_extract_ellipse_region_non_square_geometry() -> None:
    img = np.ones((140, 280), dtype=np.uint16) * 50
    ellipse = roi.EllipseRoi("e1", x1=100.0, y1=40.0, x2=180.0, y2=80.0)
    assert isinstance(ellipse, roi.RoiBase)
    masked = roi.extract_ellipse_region(img, ellipse)

    assert masked.shape == (40, 80)
    mask = np.ma.getmaskarray(masked)
    assert bool(mask[0, 0]) is True
    assert bool(mask[0, -1]) is True
    assert bool(mask[-1, 0]) is True
    assert bool(mask[-1, -1]) is True
    assert bool(mask[20, 40]) is False

    expected_area = math.pi * 40.0 * 20.0
    assert masked.count() == pytest.approx(expected_area, rel=0.01)

    partial_roi = roi.EllipseRoi("e2", x1=-20.0, y1=40.0, x2=20.0, y2=80.0)
    partial = roi.extract_ellipse_region(img, partial_roi)
    assert partial.shape == (40, 20)
    assert partial.count() == pytest.approx(0.5 * math.pi * 20.0 * 20.0, rel=0.02)

    with pytest.raises(roi.RoiError):
        roi.extract_ellipse_region(img, roi.EllipseRoi("zero", x1=10.0, y1=10.0, x2=10.0, y2=20.0))


def test_extract_line_profile_preserves_negative_slope_direction() -> None:
    h, w = 120, 200
    img = np.zeros((h, w), dtype=np.float64)
    for x in range(10, 91):
        y = 100 - x
        img[y, x] = float(x)

    roi_fwd = roi.LineRoi("neg_fwd", x1=10.0, y1=90.0, x2=90.0, y2=10.0, width_px=1.0)
    assert isinstance(roi_fwd, roi.RoiBase)
    prof_fwd = roi.extract_line_profile(img, roi_fwd, num_samples=81)

    assert prof_fwd.intensities[0] == pytest.approx(10.0, abs=1e-6)
    assert prof_fwd.intensities[-1] == pytest.approx(90.0, abs=1e-6)
    assert np.all(np.diff(prof_fwd.intensities) > 0)

    roi_rev = roi.LineRoi("neg_rev", x1=90.0, y1=10.0, x2=10.0, y2=90.0, width_px=1.0)
    prof_rev = roi.extract_line_profile(img, roi_rev, num_samples=81)
    assert np.allclose(prof_rev.intensities, prof_fwd.intensities[::-1], atol=1e-6)


def test_extract_line_profile_strip_averaging_improves_snr(
    rheed_frame_factory: Callable[..., models.Frame],
) -> None:
    frame = rheed_frame_factory(
        height=180,
        width=320,
        readout_noise_std=12.0,
        add_poisson_noise=True,
        seed=77,
    )
    roi_thin = roi.LineRoi("thin", x1=20.0, y1=80.0, x2=300.0, y2=80.0, width_px=1.0)
    roi_wide = roi.LineRoi("wide", x1=20.0, y1=80.0, x2=300.0, y2=80.0, width_px=15.0)

    prof_thin = roi.extract_line_profile(frame, roi_thin)
    prof_wide = roi.extract_line_profile(frame, roi_wide)

    assert prof_thin.timestamp_s == frame.timestamp_s
    assert prof_thin.positions_px.shape == prof_wide.positions_px.shape

    noise_thin = np.std(np.diff(prof_thin.intensities, n=2))
    noise_wide = np.std(np.diff(prof_wide.intensities, n=2))
    assert noise_wide < 0.4 * noise_thin

    edge_prof = roi.extract_line_profile(
        frame, roi.LineRoi("edge", 10.0, 0.0, 100.0, 0.0, width_px=7.0)
    )
    assert np.all(np.isfinite(edge_prof.intensities))

    with pytest.raises(roi.RoiError):
        roi.extract_line_profile(frame, roi.LineRoi("oob", 400.0, 10.0, 500.0, 10.0))


def test_roi_stats_method_saturation_and_caching() -> None:
    roi.clear_roi_stats_cache()

    arr_u8 = np.full((100, 160), 40, dtype=np.uint8)
    arr_u8[20:30, 50:70] = 255
    frame_u8 = models.Frame(data=arr_u8, timestamp_s=1.25, frame_id=5, bit_depth=8)

    rect = roi.RectRoi("spec", x1=50.0, y1=20.0, x2=90.0, y2=40.0)
    stats_rect = rect.stats(frame_u8)
    assert stats_rect.pixel_count == 800
    assert stats_rect.min_value == pytest.approx(40.0)
    assert stats_rect.max_value == pytest.approx(255.0)
    assert stats_rect.saturated_fraction == pytest.approx(0.25)
    assert stats_rect.mean == pytest.approx(0.25 * 255.0 + 0.75 * 40.0)
    assert stats_rect.total == pytest.approx(stats_rect.mean * 800.0)
    assert stats_rect.timestamp_s == pytest.approx(1.25)

    # Identical frame pixels at a newer timestamp hit the cache while updating timestamp & roi_id
    frame_u8_copy = models.Frame(data=arr_u8.copy(), timestamp_s=2.0, frame_id=6, bit_depth=8)
    rect_alias = roi.RectRoi("spec_alias", x1=50.0, y1=20.0, x2=90.0, y2=40.0)
    cached_stats = rect_alias.stats(frame_u8_copy)
    assert cached_stats.roi_id == "spec_alias"
    assert cached_stats.timestamp_s == pytest.approx(2.0)
    assert cached_stats.mean == pytest.approx(stats_rect.mean)
    cache_info = roi.get_roi_stats_cache_info()
    assert cache_info.hits == 1
    assert cache_info.misses == 1

    # EllipseRoi and LineRoi both implement RoiBase.stats
    arr_u16 = np.full((100, 160), 1000, dtype=np.uint16)
    arr_u16[40:60, 60:100] = 4095
    frame_12 = models.Frame(
        data=arr_u16, timestamp_s=2.5, frame_id=7, bit_depth=12, pixel_format="Mono12"
    )
    ellipse = roi.EllipseRoi("spot", x1=60.0, y1=40.0, x2=100.0, y2=60.0)
    stats_ell = ellipse.stats(frame_12)
    assert stats_ell.saturated_fraction == pytest.approx(1.0)
    assert stats_ell.mean == pytest.approx(4095.0)

    line = roi.LineRoi("scan", x1=65.0, y1=50.0, x2=95.0, y2=50.0, width_px=3.0)
    stats_line = line.stats(frame_12)
    assert stats_line.mean == pytest.approx(4095.0)
    assert stats_line.saturated_fraction == pytest.approx(1.0)


def test_kymograph_buffer_epochs_monotonicity_and_overflow_policies() -> None:
    # Default policy raises BufferError instead of silently discarding columns
    strict_buf = roi.KymographBuffer(max_columns=3)
    pos_a = np.arange(10, dtype=np.float64)
    for i in range(3):
        strict_buf.append(
            models.LineProfileResult(
                roi_id="line1",
                timestamp_s=0.1 * (i + 1),
                positions_px=pos_a,
                intensities=np.full(10, float(i)),
                width_px=3.0,
            )
        )
    with pytest.raises(BufferError, match="max_columns=3"):
        strict_buf.append(
            models.LineProfileResult(
                roi_id="line1",
                timestamp_s=0.4,
                positions_px=pos_a,
                intensities=np.full(10, 3.0),
                width_px=3.0,
            )
        )
    assert strict_buf.num_frames == 3

    # WARN_DROP policy emits RuntimeWarning when discarding oldest columns
    buf = roi.KymographBuffer(max_columns=5, on_overflow=roi.OverflowPolicy.WARN_DROP)
    assert buf.num_frames == 0
    assert buf.image.shape == (0, 0)

    for i in range(5):
        reset = buf.append(
            models.LineProfileResult(
                roi_id="line1",
                timestamp_s=0.1 * (i + 1),
                positions_px=pos_a,
                intensities=np.full(10, float(i)),
                width_px=3.0,
            )
        )
        assert reset is False

    with pytest.warns(RuntimeWarning, match="discarding 1 oldest column"):
        reset = buf.append(
            models.LineProfileResult(
                roi_id="line1",
                timestamp_s=0.6,
                positions_px=pos_a,
                intensities=np.full(10, 5.0),
                width_px=3.0,
            )
        )
    assert reset is False

    assert buf.epoch == 1
    assert buf.num_frames == 5
    assert buf.image.shape == (10, 5)
    assert np.allclose(buf.timestamps_s, [0.2, 0.3, 0.4, 0.5, 0.6])
    assert buf.image[0, -1] == pytest.approx(5.0)

    with pytest.raises(ValueError, match="strictly increasing"):
        buf.append(
            models.LineProfileResult(
                roi_id="line1",
                timestamp_s=0.6,
                positions_px=pos_a,
                intensities=np.zeros(10),
                width_px=3.0,
            )
        )

    pos_b = np.arange(15, dtype=np.float64)
    reset = buf.append(
        models.LineProfileResult(
            roi_id="line1",
            timestamp_s=0.7,
            positions_px=pos_b,
            intensities=np.ones(15) * 9.0,
            width_px=3.0,
        )
    )
    assert reset is True
    assert buf.last_append_reset_epoch is True
    assert buf.epoch == 2
    assert buf.image.shape == (15, 1)
    assert buf.timestamps_s.tolist() == [pytest.approx(0.7)]
