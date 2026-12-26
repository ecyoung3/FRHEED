---
name: frheed-code-review
description: >-
  Code review and authoring checklist for the FRHEED repository, capturing project
  conventions on imports, docstrings, magic numbers, numeric style, control flow,
  OOP abstractions, error handling, and avoiding thin wrappers. Use before opening
  or reviewing any PR in FRHEED.
---

# FRHEED Code Review Checklist

Apply these rules when writing new code or reviewing diffs in FRHEED, in addition to
automated checks (`ruff format --check`, `ruff check .`, `pyrefly check`, `pytest`).

## 1. Imports & Module Structure

- **Import modules, not individual functions or classes** (following the Google Python
  Style Guide):
  - Prefer `import pathlib` (`pathlib.Path`), `import dataclasses`, `import functools`,
    `from frheed.core import analysis, config, models`, and `from PyQt6 import QtGui`
    over `from pathlib import Path` or `from frheed.core.analysis import compute_oscillation_spectrum`.
  - Standard exceptions: `typing` / `collections.abc` typing primitives (e.g. `Any`,
    `Literal`, `Callable`, `Mapping`), `import numpy as np`, `import numpy.typing as npt`,
    and `from scipy import ndimage, optimize, signal`.
- **Keep `__init__.py` empty** as a rule of thumb. Do not create re-export barrels in
  subpackages such as `src/frheed/core/__init__.py`.
- **Do not define `__all__`:** Wildcard imports (`from mod import *`) are discouraged,
  so modules should not define `__all__`.
- **Avoid `from __future__ import annotations`** unless genuinely required (e.g.
  forward references or `TYPE_CHECKING`-only types). Python 3.12+ supports modern union
  and generic syntax natively.
- **Avoid in-function imports** (`# noqa: PLC0415`). Because `PyQt6`, `matplotlib`, and
  `opencv-python` are required package dependencies, import them at module top level in
  UI/legacy modules (while keeping `src/frheed/core/` free of UI/Qt and hardware-SDK
  imports).

## 2. Docstrings & Documentation

- **Complete Google-style docstrings:**
  - Public functions with non-trivial arguments must include `Args:`, `Returns:`, and
    (when raising explicit errors) `Raises:` sections.
  - Public classes and dataclasses must include an `Attributes:` section.
  - Always specify physical units (e.g. pixels, seconds, Hz, Angstroms, kV, K).
- **Explain domain concepts and model validity:** When implementing physics or
  crystallographic formulas (e.g. RHEED camera constant, thermal expansion), explain
  what each variable means, how the formula is used, and its regime of validity.
- **Do not state non-dependencies** in module docstrings (avoid "zero Qt, OpenCV, or
  Matplotlib dependencies"—describe what the module does).

## 3. Magic Numbers & Numeric Hygiene

- **No unexplained magic numbers:** Extract numeric thresholds, multipliers, conversion
  factors, and numerical floors (e.g. MAD-to-sigma `1.4826`, BT.601 luma weights,
  fitting window multipliers, epsilon floors) into named module-level constants with
  comments explaining their mathematical, physical, or algorithmic derivation.
- **Name raw hex colors inline:** Always pair raw color hex literals (e.g. `"#E69F00"`)
  with a brief inline comment identifying the color (e.g. `# Okabe-Ito orange`).
- **Promote repeated app/domain literals** (e.g. `APP_NAME = "FRHEED"`) to module-level
  constants.
- **Compare to `0`, not `0.0`:** Prefer `x <= 0`, `x > 0`, `x == 0` over comparing
  against `0.0`.
- **Prefer `np.nan` / `np.inf`** over `float("nan")` / `float("inf")` when NumPy is
  already imported.
- **Avoid redundant `float(...)` casts:** Do not wrap values that are already `float`
  or intermediate `np.float64` expressions in `float(...)`. Only convert NumPy scalars
  to Python `float` at public API / dataclass boundaries where native `float` is
  required.

## 4. Control Flow, Modularity & Abstractions

- **Collapse redundant guard clauses:** Combine adjacent `if` conditions that return
  the same sentinel value when doing so preserves clarity and short-circuit safety.
- **Factor out repeated validation:** Extract shared input checks (e.g. paired 1D
  finite strictly-increasing array validation) into reusable helper functions rather
  than repeating validation blocks across functions.
- **Decompose multi-method or long functions:** Give distinct algorithms (e.g. FFT vs.
  Lomb-Scargle) their own dedicated, independently testable functions.
- **Use `enum.StrEnum` (or `Literal`, not both):** Prefer a single `enum.StrEnum` type
  for enumerated parameters rather than accepting a union of an enum and `Literal[...]`.
- **Use `match`/`case`** for multi-branch character or tag dispatch where clearer than
  long `if`/`elif` chains.
- **Use `@classmethod` factories** (e.g. `StreakPeakResult.empty()`) instead of
  repeating empty dataclass constructions.
- **Use inheritance and structured domain types** where natural:
  - Share common ROI attributes, bounds normalization, and abstract `stats(frame)`
    behavior via a common base class (`RoiBase`).
  - Prefer structured domain types (e.g. `CrystalPlane`) over ad-hoc string helpers.
- **Avoid thin pass-through wrappers:** Call the underlying function directly instead
  of defining a 1-line wrapper that only forwards arguments.
- **Keyword-only boolean parameters:** Make boolean flags keyword-only (`*, flag: bool`)
  and update callers rather than suppressing `FBT001`/`FBT002`.
- **Never discard data silently:** When a bounded buffer or accumulator overflows,
  raise an error or emit an explicit warning—never silently drop entries.
- **Prefer stdlib/NumPy/SciPy primitives** where an existing function fits cleanly
  without unnecessary overhead or custom reimplementation.

## 5. Testing Conventions

- **Parametrize input permutations:** Use `@pytest.mark.parametrize` when testing
  multiple input/output cases for the same function rather than repeating assertion
  blocks inside a single test.
- **Avoid redundant or speculative tests:** Do not add meta-tests for static import
  rules or backward-compatibility tests for deprecated modules unless specifically
  required.
