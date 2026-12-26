"""Functions for computing values from plots.

Delegates core spectral analysis and peak detection to ``frheed.core.analysis``.
"""

import numpy as np
import numpy.typing as npt

from frheed.core import analysis, formatting, models


def calc_fft(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | tuple[None, None]:
    """Calculate the detrended, Hann-windowed FFT power spectrum of a 1D series.

    Args:
        x: Strictly increasing timestamp or position values.
        y: Intensity values.

    Returns:
        ``(frequencies_hz, power)`` arrays, or ``(None, None)`` if the inputs are
        empty, non-finite, too short (< 8 samples), non-monotonic, or constant.
    """
    x_arr, y_arr = formatting.snip_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
    )

    if (
        x_arr.ndim != 1
        or y_arr.ndim != 1
        or x_arr.size < 8
        or not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr)))
        or np.any(np.diff(x_arr) <= 0)
        or np.std(y_arr) == 0
    ):
        return None, None

    try:
        result = analysis.compute_oscillation_spectrum(
            x_arr,
            y_arr,
            min_freq_hz=0.0,
            method=models.SpectrumMethod.FFT,
            detrend_order=1,
            zero_pad_factor=4,
        )
    except ValueError:
        return None, None

    if result.frequencies_hz.size == 0 or np.max(result.power) <= 0:
        return None, None

    return (result.frequencies_hz, result.power)


def apply_cutoffs(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    minval: float | None = None,
    maxval: float | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return finite ``(x, y)`` pairs falling within ``[minval, maxval]``.

    Args:
        x: 1D independent variable values.
        y: 1D dependent variable values (truncated to match ``x`` if lengths differ).
        minval: Inclusive lower bound on ``x``, or ``None``.
        maxval: Inclusive upper bound on ``x``, or ``None``.

    Returns:
        Filtered ``(x, y)`` 1D ``float64`` arrays.
    """
    x_arr, y_arr = formatting.snip_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
    )
    return analysis.apply_cutoffs(x_arr, y_arr, min_val=minval, max_val=maxval)


def detect_peaks(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    min_freq: float | None = 0.0,
) -> list[float] | None:
    """Detect scale-invariant spectral peaks above ``min_freq`` Hz.

    Args:
        x: 1D frequency grid in Hz.
        y: 1D spectral power values.
        min_freq: Inclusive lower frequency cutoff in Hz, or ``None`` for ``0.0``.

    Returns:
        Refined peak frequencies in Hz sorted strongest-first, or ``None`` if the inputs
        are empty or invalid.
    """
    x_arr, y_arr = formatting.snip_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
    )
    if x_arr.size < 3:
        return None

    low_freq = 0.0 if min_freq is None else min_freq
    try:
        return analysis.detect_spectrum_peaks(x_arr, y_arr, min_freq_hz=low_freq)
    except ValueError:
        return None
