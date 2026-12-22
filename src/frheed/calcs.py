"""Functions for computing values from plots.

Delegates core spectral analysis and peak detection to ``frheed.core.analysis``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from frheed.core.analysis import (
    apply_cutoffs as _core_apply_cutoffs,
)
from frheed.core.analysis import (
    compute_oscillation_spectrum,
    detect_spectrum_peaks,
)
from frheed.core.formatting import snip_arrays

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray


def calc_fft(
    x: ArrayLike,
    y: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | tuple[None, None]:
    """Calculate the detrended, Hann-windowed FFT power spectrum of a 1D series.

    Args:
        x: Strictly increasing timestamp or position values.
        y: Intensity values.

    Returns:
        ``(frequencies_hz, power)`` arrays, or ``(None, None)`` if the inputs are
        empty, non-finite, too short (< 8 samples), non-monotonic, or constant.
    """
    x_arr, y_arr = snip_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))

    if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.size < 8:
        return None, None
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        return None, None
    if np.any(np.diff(x_arr) <= 0.0):
        return None, None
    if float(np.std(y_arr)) == 0.0:
        return None, None

    try:
        result = compute_oscillation_spectrum(
            x_arr,
            y_arr,
            min_freq_hz=0.0,
            method="fft",
            detrend_order=1,
            zero_pad_factor=4,
        )
    except ValueError:
        return None, None

    if result.frequencies_hz.size == 0 or float(np.max(result.power)) <= 0.0:
        return None, None

    return (result.frequencies_hz, result.power)


def apply_cutoffs(
    x: ArrayLike,
    y: ArrayLike,
    minval: float | None = None,
    maxval: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return finite ``(x, y)`` pairs falling within ``[minval, maxval]``."""
    x_arr, y_arr = snip_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    return _core_apply_cutoffs(x_arr, y_arr, min_val=minval, max_val=maxval)


def detect_peaks(
    x: ArrayLike,
    y: ArrayLike,
    min_freq: float | None = 0.0,
) -> list[float] | None:
    """Detect scale-invariant spectral peaks above ``min_freq`` Hz.

    Returns a list of refined peak frequencies (sorted strongest-first), or ``None``
    if the inputs are empty or invalid.
    """
    x_arr, y_arr = snip_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    if x_arr.size < 3:
        return None

    low_freq = 0.0 if min_freq is None else float(min_freq)
    try:
        return detect_spectrum_peaks(x_arr, y_arr, min_freq_hz=low_freq)
    except ValueError:
        return None
