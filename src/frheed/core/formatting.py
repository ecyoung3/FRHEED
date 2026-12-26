"""Value formatting and array-alignment utilities."""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

_SI_PREFIXES: dict[int, str] = {
    -9: "n",
    -6: "µ",
    -3: "m",
    -2: "c",
    -1: "d",
    0: "",
    3: "k",
    6: "M",
    9: "G",
}

_NO_SPACE_UNITS: frozenset[str] = frozenset({"%"})
_UNSCALED_UNITS: frozenset[str] = frozenset({"dB", "Hz", "%"})


def _format_number(value: float, precision: int | None) -> str:
    if precision is None:
        return f"{value:,g}"
    if precision < 0:
        raise ValueError(f"precision must be >= 0 or None, got {precision!r}")
    return f"{value:.{precision}f}"


def unit_string(
    value: float,
    unit: str | None,
    sep: str | None = None,
    precision: int | None = 2,
) -> str:
    """Format a scalar value with SI prefix scaling and unit label.

    Handles ``precision=0``, zero, negative numbers, non-finite values, and
    already-prefixed units (e.g. ``3_000_000 µm -> "3 m"``).

    Args:
        value: Numeric value to format.
        unit: Unit symbol (e.g. ``"s"``, ``"µm"``, ``"Hz"``, ``"%"``), or ``None`` for
            dimensionless formatting.
        sep: Separator between number and unit; defaults to ``" "`` (or ``""`` for ``"%"``).
        precision: Number of decimal places (``>= 0``), or ``None`` for general ``g`` format.

    Returns:
        Formatted string combining scaled value and unit.

    Raises:
        ValueError: If ``precision`` is negative.
    """
    effective_sep = " " if sep is None else sep
    if unit and any(token in unit for token in _NO_SPACE_UNITS):
        effective_sep = ""

    if not math.isfinite(value):
        num_str = str(value)
        return f"{num_str}{effective_sep}{unit}" if unit else num_str

    # Avoid "-0.00" output for negative zero
    if value == 0:
        value = 0.0

    if not unit:
        return _format_number(value, precision)

    if unit in _UNSCALED_UNITS or "/" in unit:
        return f"{_format_number(value, precision)}{effective_sep}{unit}"

    prefixes = dict(_SI_PREFIXES)
    if unit.endswith("s"):
        prefixes = {mag: sym for mag, sym in prefixes.items() if mag % 3 == 0}

    magnitudes: dict[str, int] = {sym: mag for mag, sym in prefixes.items() if sym}
    magnitudes["u"] = -6

    sign = "-" if value < 0 else ""
    abs_val = abs(value)

    # Only interpret leading character as SI prefix for 2-char prefixed units like "µm", "ms", "kV"
    if len(unit) == 2 and unit[0] in magnitudes and unit[1].isalpha():
        abs_val *= 10.0 ** magnitudes[unit[0]]
        unit_type = unit[1:]
    else:
        unit_type = unit

    if abs_val == 0:
        magnitude = 0
    else:
        raw_mag = math.floor(math.log10(abs_val))
        if raw_mag in prefixes:
            magnitude = raw_mag
        else:
            sorted_mags = sorted(prefixes.keys())
            lower_or_equal = [m for m in sorted_mags if m <= raw_mag]
            magnitude = lower_or_equal[-1] if lower_or_equal else sorted_mags[0]

    scaled_value = abs_val / (10.0**magnitude)
    prefix = prefixes[magnitude]
    formatted = _format_number(scaled_value, precision)
    return f"{sign}{formatted}{effective_sep}{prefix}{unit_type}"


def snip_arrays(*arrays: npt.NDArray[Any] | Sequence[Any]) -> list[npt.NDArray[Any]]:
    """Truncate all input 1D arrays or sequences to the length of the shortest one.

    Returns O(1) NumPy slices (views) without copying or element-by-element Python iteration.

    Args:
        *arrays: One or more 1D NumPy arrays or Python sequences.

    Returns:
        List of NumPy arrays each sliced to ``min(len(a) for a in arrays)``.
    """
    if not arrays:
        return []
    converted: list[npt.NDArray[Any]] = [
        arr if isinstance(arr, np.ndarray) else np.asarray(arr) for arr in arrays
    ]
    min_len = min(int(a.shape[0]) for a in converted)
    return [a[:min_len] for a in converted]
