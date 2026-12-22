"""Backward-compatibility and bug-fix regression tests for legacy top-level modules."""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from frheed import calcs, constants, image_processing, image_util, materials, utils

OscFactory = Callable[..., tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]


def test_calcs_nan_validation_and_n_minus_1_spacing() -> None:
    # Regression: `np.nan in arr` used to return False in NumPy!
    t = np.linspace(0.0, 10.0, 100)
    y = np.sin(2.0 * np.pi * 0.8 * t)
    y_nan = y.copy()
    y_nan[12] = np.nan
    assert calcs.calc_fft(t, y_nan) == (None, None)

    y_inf = y.copy()
    y_inf[12] = np.inf
    assert calcs.calc_fft(t, y_inf) == (None, None)

    # Regression: dt = (t[-1] - t[0]) / len(t) biased short-window FFT frequency high by N/(N-1)
    # With N=25, N/(N-1) = 1.0417 (+4.2% error); fixed N-1 gives < 1.5% error!
    f_true = 1.0
    t_short = np.linspace(0.0, 4.0, 25)
    y_short = np.cos(2.0 * np.pi * f_true * t_short)
    freqs, psd = calcs.calc_fft(t_short, y_short)
    assert freqs is not None
    assert psd is not None
    peaks = calcs.detect_peaks(freqs, psd, min_freq=0.1)
    assert peaks is not None
    assert len(peaks) >= 1
    assert abs(peaks[0] - f_true) / f_true < 0.015


def test_calcs_detect_peaks_scale_invariant_and_no_global_seterr(
    oscillation_factory: OscFactory,
) -> None:
    # Regression: hardcoded height >= 1.5 missed normalized [0, 1] PSD peaks!
    f_true = 0.72
    t, y = oscillation_factory(
        duration_s=20.0, fps=20.0, freq_hz=f_true, osc_amp=0.2, bg_amp=0.0, noise_std=0.01, seed=9
    )
    freqs, psd = calcs.calc_fft(t, y)
    assert freqs is not None
    assert psd is not None
    assert float(np.max(psd)) < 1.0  # Would have been completely missed by legacy 1.5 threshold!
    peaks = calcs.detect_peaks(freqs, psd, min_freq=0.05)
    assert peaks is not None
    assert len(peaks) >= 1
    assert abs(peaks[0] - f_true) / f_true < 0.02

    # Regression: calcs import must NOT set global numpy error policy to "ignore"
    err_state = np.geterr()
    assert err_state["divide"] != "ignore"


def test_image_util_line_region_fixes_mask_orientation_and_axes() -> None:
    # Non-square image (120 x 240)
    img = np.arange(120 * 240, dtype=np.uint32).reshape((120, 240))

    # Negative-slope line from (10, 90) to (90, 10)
    line_reg = image_util.get_line_region(img, 10, 90, 90, 10, thickness=1)
    assert isinstance(line_reg, np.ma.MaskedArray)
    line_mask = np.ma.getmaskarray(line_reg)
    # Regression: legacy code initialized mask=zeros and drew zeros, leaving nothing masked!
    assert bool(np.any(line_mask)) is True
    # Endpoints (10, 90) -> local [80, 0] and (90, 10) -> local [0, 80] must be UNMASKED
    assert bool(line_mask[80, 0]) is False
    assert bool(line_mask[0, 80]) is False
    # Opposite diagonal corners (10, 10) -> [0, 0] and (90, 90) -> [80, 80] must be MASKED
    assert bool(line_mask[0, 0]) is True
    assert bool(line_mask[80, 80]) is True

    # Non-square line bounding box: dx=120, dy=40 (verify x/y are never swapped!)
    wide_line = image_util.get_line_region(img, 20, 10, 140, 50, thickness=1)
    assert wide_line.shape == (41, 121)
    wide_mask = np.ma.getmaskarray(wide_line)
    assert bool(wide_mask[0, 0]) is False
    assert bool(wide_mask[40, 120]) is False
    assert bool(wide_mask[0, 120]) is True
    assert bool(wide_mask[40, 0]) is True


def test_image_util_rect_and_ellipse_regions() -> None:
    img = np.ones((100, 180), dtype=np.uint8) * 12
    rect = image_util.get_rectangle_region(img, 20, 10, 80, 50)
    assert rect.shape == (40, 60)

    ell = image_util.get_ellipse_region(img, 20, 10, 80, 50)
    assert isinstance(ell, np.ma.MaskedArray)
    assert ell.shape == (40, 60)
    ell_mask = np.ma.getmaskarray(ell)
    assert bool(ell_mask[0, 0]) is True
    assert bool(ell_mask[20, 30]) is False


def test_image_processing_normalize_and_apply_cmap_fixes() -> None:
    # Regression: normalize must not mutate float32 input or divide by zero
    f32 = np.array([[0.0, 2.0], [4.0, 8.0]], dtype=np.float32)
    orig = f32.copy()
    normed = image_processing.normalize(f32)
    assert np.array_equal(f32, orig)
    assert normed.dtype == np.uint8
    assert normed[1, 1] == 255

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        zero_norm = image_processing.normalize(np.zeros((8, 8), dtype=np.float32))
    assert np.all(zero_norm == 0)

    # Cached LUT apply_cmap works on uint8 and float32, RGB and BGR
    gray = np.arange(64, dtype=np.uint8).reshape((8, 8))
    rgb = image_processing.apply_cmap(gray, "Spectral", bgr_order=False)
    bgr = image_processing.apply_cmap(gray, "Spectral", bgr_order=True)
    assert rgb.shape == (8, 8, 3)
    assert rgb.dtype == np.uint8
    assert np.array_equal(bgr, rgb[:, :, ::-1])


def test_utils_materials_and_constants_backward_compatibility() -> None:
    # Regression: utils.unit_string precision=0 used to be ignored
    assert utils.unit_string(12.34, "Hz", precision=0) == "12 Hz"
    assert utils.unit_string(50.6, "%", precision=0) == "51%"

    # Backward-compatible materials exports
    assert "GaAs" in materials.BINARY_LATTICE_PARAMETERS
    assert "GaAs" in materials.MATERIAL_LIBRARY
    assert materials.CrystalStructure.ZINC_BLENDE.value == "Zinc blende"

    # Constants exported cleanly
    assert isinstance(constants.DATA_DIR, str)
    assert isinstance(constants.CONFIG_DIR, str)
    assert isinstance(constants.LOG_DIR, str)
    assert isinstance(constants.COLOR_DICT, dict)
    assert "blue" in constants.COLOR_DICT
