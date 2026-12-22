"""Unit tests for ``frheed.core.roi``."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from frheed.core.models import EllipseRoi, Frame, LineProfileResult, LineRoi, RectRoi
from frheed.core.roi import (
    KymographBuffer,
    RoiError,
    compute_roi_stats,
    extract_ellipse_region,
    extract_line_profile,
    extract_rect_region,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def test_extract_rect_region_non_square_and_clamping() -> None:
    # Non-square image: height=120, width=260; pixel value encodes row + col
    h, w = 120, 260
    rows = np.arange(h, dtype=np.float32)[:, None] * 1000.0
    cols = np.arange(w, dtype=np.float32)[None, :]
    grid = rows + cols

    # Reversed bounds (x2 < x1, y2 < y1) normalize cleanly
    roi = RectRoi("r1", x1=200.0, y1=80.0, x2=150.0, y2=30.0)
    region = extract_rect_region(grid, roi)
    assert region.shape == (50, 50)
    assert region[0, 0] == pytest.approx(30 * 1000.0 + 150.0)

    # Mutating returned region must not mutate source image
    region[0, 0] = -1.0
    assert grid[30, 150] == pytest.approx(30 * 1000.0 + 150.0)

    # Clamping partially out-of-bounds rectangle
    edge_roi = RectRoi("r2", x1=-10.0, y1=100.0, x2=20.0, y2=150.0)
    clamped = extract_rect_region(grid, edge_roi)
    assert clamped.shape == (20, 20)

    # Completely out-of-bounds raises RoiError
    with pytest.raises(RoiError):
        extract_rect_region(grid, RectRoi("oob", x1=300.0, y1=10.0, x2=350.0, y2=50.0))


def test_extract_ellipse_region_non_square_geometry() -> None:
    # Non-square image (140 x 280), non-square ellipse (rx=40, ry=20)
    img = np.ones((140, 280), dtype=np.uint16) * 50
    roi = EllipseRoi("e1", x1=100.0, y1=40.0, x2=180.0, y2=80.0)
    masked = extract_ellipse_region(img, roi)

    assert masked.shape == (40, 80)
    mask = np.ma.getmaskarray(masked)
    # Four bounding-box corners must be masked out (mask == True)
    assert bool(mask[0, 0]) is True
    assert bool(mask[0, -1]) is True
    assert bool(mask[-1, 0]) is True
    assert bool(mask[-1, -1]) is True
    # Center pixel must be unmasked (mask == False)
    assert bool(mask[20, 40]) is False

    # Unmasked pixel count matches pi * rx * ry within 1%
    expected_area = math.pi * 40.0 * 20.0
    actual_count = masked.count()
    assert actual_count == pytest.approx(expected_area, rel=0.01)

    # Partially off-screen ellipse still keeps unclipped curvature
    partial_roi = EllipseRoi("e2", x1=-20.0, y1=40.0, x2=20.0, y2=80.0)
    partial = extract_ellipse_region(img, partial_roi)
    assert partial.shape == (40, 20)
    assert partial.count() == pytest.approx(0.5 * math.pi * 20.0 * 20.0, rel=0.02)

    with pytest.raises(RoiError):
        extract_ellipse_region(img, EllipseRoi("zero", x1=10.0, y1=10.0, x2=10.0, y2=20.0))


def test_extract_line_profile_preserves_negative_slope_direction() -> None:
    # Construct a non-square image where ONLY the anti-diagonal (x + y == 100) has a bright ramp
    # and the positive diagonal (x == y) is zero!
    h, w = 120, 200
    img = np.zeros((h, w), dtype=np.float64)
    for x in range(10, 91):
        y = 100 - x  # goes from (10, 90) to (90, 10): negative slope!
        img[y, x] = float(x)  # linearly ramps from 10 at (10, 90) up to 90 at (90, 10)

    roi_fwd = LineRoi("neg_fwd", x1=10.0, y1=90.0, x2=90.0, y2=10.0, width_px=1.0)
    prof_fwd = extract_line_profile(img, roi_fwd, num_samples=81)

    # Endpoints must read 10.0 -> 90.0 (not 0 from swapped positive diagonal!)
    assert prof_fwd.intensities[0] == pytest.approx(10.0, abs=1e-6)
    assert prof_fwd.intensities[-1] == pytest.approx(90.0, abs=1e-6)
    assert np.all(np.diff(prof_fwd.intensities) > 0.0)

    # Reversing endpoints must strictly reverse the profile (90.0 -> 10.0)
    roi_rev = LineRoi("neg_rev", x1=90.0, y1=10.0, x2=10.0, y2=90.0, width_px=1.0)
    prof_rev = extract_line_profile(img, roi_rev, num_samples=81)
    assert np.allclose(prof_rev.intensities, prof_fwd.intensities[::-1], atol=1e-6)


def test_extract_line_profile_strip_averaging_improves_snr(
    rheed_frame_factory: Callable[..., Frame],
) -> None:
    frame = rheed_frame_factory(
        height=180,
        width=320,
        readout_noise_std=12.0,
        add_poisson_noise=True,
        seed=77,
    )
    roi_thin = LineRoi("thin", x1=20.0, y1=80.0, x2=300.0, y2=80.0, width_px=1.0)
    roi_wide = LineRoi("wide", x1=20.0, y1=80.0, x2=300.0, y2=80.0, width_px=15.0)

    prof_thin = extract_line_profile(frame, roi_thin)
    prof_wide = extract_line_profile(frame, roi_wide)

    assert prof_thin.timestamp_s == frame.timestamp_s
    assert prof_thin.positions_px.shape == prof_wide.positions_px.shape

    # High-frequency noise (second difference std) must drop substantially with width_px=15
    noise_thin = float(np.std(np.diff(prof_thin.intensities, n=2)))
    noise_wide = float(np.std(np.diff(prof_wide.intensities, n=2)))
    assert noise_wide < 0.4 * noise_thin

    # Boundary strip averaging must not produce NaNs
    edge_prof = extract_line_profile(frame, LineRoi("edge", 10.0, 0.0, 100.0, 0.0, width_px=7.0))
    assert np.all(np.isfinite(edge_prof.intensities))

    with pytest.raises(RoiError):
        extract_line_profile(frame, LineRoi("oob", 400.0, 10.0, 500.0, 10.0))


def test_compute_roi_stats_and_saturation_detection() -> None:
    # 8-bit frame with 25% of pixels in rect ROI saturated at 255
    arr_u8 = np.full((100, 160), 40, dtype=np.uint8)
    arr_u8[20:30, 50:70] = 255  # 200 pixels saturated inside a 20x40 (800 px) rect ROI
    frame_u8 = Frame(data=arr_u8, timestamp_s=1.25, frame_id=5, bit_depth=8)

    rect = RectRoi("spec", x1=50.0, y1=20.0, x2=90.0, y2=40.0)
    stats_rect = compute_roi_stats(frame_u8, rect)
    assert stats_rect.pixel_count == 800
    assert stats_rect.min_value == pytest.approx(40.0)
    assert stats_rect.max_value == pytest.approx(255.0)
    assert stats_rect.saturated_fraction == pytest.approx(0.25)
    assert stats_rect.mean == pytest.approx(0.25 * 255.0 + 0.75 * 40.0)
    assert stats_rect.total == pytest.approx(stats_rect.mean * 800.0)
    assert stats_rect.timestamp_s == pytest.approx(1.25)

    # 12-bit frame (ceiling 4095 stored in uint16)
    arr_u16 = np.full((100, 160), 1000, dtype=np.uint16)
    arr_u16[40:60, 60:100] = 4095
    frame_12 = Frame(data=arr_u16, timestamp_s=2.5, frame_id=6, bit_depth=12, pixel_format="Mono12")
    ellipse = EllipseRoi("spot", x1=60.0, y1=40.0, x2=100.0, y2=60.0)
    stats_ell = compute_roi_stats(frame_12, ellipse)
    assert stats_ell.saturated_fraction == pytest.approx(1.0)
    assert stats_ell.mean == pytest.approx(4095.0)


def test_kymograph_buffer_epochs_and_monotonicity() -> None:
    buf = KymographBuffer(max_columns=5)
    assert buf.num_frames == 0
    assert buf.image.shape == (0, 0)

    pos_a = np.arange(10, dtype=np.float64)
    for i in range(6):
        p = LineProfileResult(
            roi_id="line1",
            timestamp_s=0.1 * (i + 1),
            positions_px=pos_a,
            intensities=np.full(10, float(i)),
            width_px=3.0,
        )
        reset = buf.append(p)
        assert reset is False

    # Ring buffer kept newest 5 columns
    assert buf.epoch == 1
    assert buf.num_frames == 5
    assert buf.image.shape == (10, 5)
    assert np.allclose(buf.timestamps_s, [0.2, 0.3, 0.4, 0.5, 0.6])
    assert buf.image[0, -1] == pytest.approx(5.0)

    # Non-monotonic timestamp within same epoch raises ValueError
    with pytest.raises(ValueError, match="strictly increasing"):
        buf.append(
            LineProfileResult(
                roi_id="line1",
                timestamp_s=0.6,
                positions_px=pos_a,
                intensities=np.zeros(10),
                width_px=3.0,
            )
        )

    # Changing profile length starts a new epoch cleanly with reset flag
    pos_b = np.arange(15, dtype=np.float64)
    reset = buf.append(
        LineProfileResult(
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
