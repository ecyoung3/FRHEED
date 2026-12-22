# Project Structure

FRHEED uses a `src/` layout managed by [`uv`](https://docs.astral.sh/uv/) and `hatchling`.
Package metadata and dependencies live in [`pyproject.toml`](../pyproject.toml); each major
development tool has its own root TOML configuration file. The default local Python version is
pinned in [`.python-version`](../.python-version) (`3.14`, supporting `>=3.12`).

## Directory Layout

```text
FRHEED/
├── pyproject.toml           # Package metadata, dependency groups/extras, hatchling build
├── uv.lock                  # Committed lockfile managed by uv
├── .python-version          # Default local Python version (3.14)
├── ruff.toml                # Ruff formatter and strict Google-style lint rules
├── pyrefly.toml             # Pyrefly static type-checking configuration
├── pytest.toml              # Pytest 9+ configuration and custom test markers
├── .github/workflows/ci.yml # Lint, type-check, and cross-OS test workflow
├── docs/                    # Project documentation
├── src/frheed/
│   ├── __init__.py          # Package version (__version__), read dynamically by hatchling
│   ├── core/                # Headless RHEED physics, ROI/spectral DSP, models (zero UI/SDK deps)
│   ├── cameras/             # Camera backends (SpinnakerC ctypes, USB, synthetic; legacy flir/usb)
│   ├── ui/                  # Active PyQt6 UI rewrite
│   ├── widgets/             # Legacy PyQt5-era widgets (deprecated; excluded from Ruff/Pyrefly)
│   └── resources/           # Packaged icons and static assets
└── tests/                   # Headless pytest suite (+ optional @pytest.mark.hardware tests)
```

> `*_scratch.py` scripts under `src/frheed/` are developer scratchpads excluded from wheel/sdist
> builds, Ruff, and Pyrefly.

## Dependencies and Where to Put Packages

Dependencies are split in [`pyproject.toml`](../pyproject.toml) so headless analysis and CI never
require GUI or camera-vendor binaries:

| Section in `pyproject.toml` | Purpose | Rules |
| :--- | :--- | :--- |
| `[project].dependencies` | Headless runtime core (`numpy`, `scipy`, `platformdirs`) | Keep minimal; **no** Qt, OpenCV, or hardware SDK packages. |
| `[project.optional-dependencies].usb` | Generic USB camera capture (`opencv-python`) | Lazy-imported by camera backends. |
| `[project.optional-dependencies].gui` | Desktop UI stack (`PyQt6`, `pyqtgraph`, `matplotlib`, `attrs`, `opencv-python`) | UI layer only; never imported by `frheed.core`. |
| `[project.optional-dependencies].all` | Combined `gui` + `usb` extras | Convenience install for full desktop setups. |
| `[dependency-groups].dev` | Test, lint, and type-check tools (`pytest`, `pytest-cov`, `ruff`, `pyrefly`, etc.) | Installed automatically by `uv sync`. Do not add `uv` itself here. |

**FLIR / Spinnaker cameras:** Do not add `PySpin` as a Python dependency. `PySpin` wheels lag new
Python releases; FLIR cameras are supported via runtime `ctypes` bindings against the system
Spinnaker SDK C library (`SpinnakerC`).

## Updating Dependencies

1. Edit constraints in [`pyproject.toml`](../pyproject.toml) under the appropriate section above.
2. Refresh `uv.lock` and `.venv` (`uv lock` / `uv lock --upgrade-package <pkg>`, then `uv sync`).
3. Verify CI checks locally before opening a PR:
   - `uv run ruff format --check`
   - `uv run ruff check .`
   - `uv run pyrefly check`
   - `uv run pytest -m "not hardware"`

## Tooling Scope & Exclusions

- **Ruff** ([`ruff.toml`](../ruff.toml)): Targets Python 3.12+ with 100-char lines, Google-style
  docstrings (`convention = "google"`), required type annotations (`ANN`), lazy logging (`G`/`LOG`),
  no `print()` in `src/` (`T20`), and banned legacy `typing.*` aliases (`TID251`). Legacy
  `src/frheed/widgets`, `src/frheed/cameras/flir`, `src/frheed/cameras/usb`, and `*_scratch.py`
  are excluded during migration.
- **Pyrefly** ([`pyrefly.toml`](../pyrefly.toml)): Strict static type checking on active packages
  and `tests/`; excludes legacy `widgets/`, `cameras/flir/`, `cameras/usb/`, and `*_scratch.py`.
- **pytest** ([`pytest.toml`](../pytest.toml)): Tests requiring physical cameras must use
  `@pytest.mark.hardware` so default CI runs (`-m "not hardware"`) stay deterministic on Ubuntu
  and Windows across Python 3.12 and 3.14.
