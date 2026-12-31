# Project Structure

FRHEED uses a `src/` layout managed by [`uv`](https://docs.astral.sh/uv/) with `uv_build`.
Package metadata, version, and dependencies live in [`pyproject.toml`](../pyproject.toml); each
major development tool has its own root TOML configuration file. The default local Python version
is pinned in [`.python-version`](../.python-version) (`3.14`, supporting `>=3.12`).

## Directory Layout

```text
FRHEED/
├── pyproject.toml           # Package metadata, version, dependencies, uv_build
├── uv.lock                  # Committed lockfile managed by uv
├── .python-version          # Default local Python version (3.14)
├── ruff.toml                # Ruff formatter and strict Google-style lint rules
├── pyrefly.toml             # Pyrefly static type-checking configuration
├── pytest.toml              # Pytest 9+ configuration and custom test markers
├── .gitattributes           # Enforces LF line endings for POSIX Git hooks
├── .githooks/pre-push       # Pre-push hook running Ruff format/lint and Pyrefly
├── .github/workflows/ci.yml # Lint, type-check, and cross-OS test workflow
├── docs/                    # Project documentation
├── src/frheed/
│   ├── __init__.py          # Exposes __version__ via importlib.metadata
│   ├── core/                # Headless RHEED physics, ROI/spectral DSP, models (zero UI/SDK deps)
│   ├── cameras/             # Camera backends (SpinnakerC ctypes, USB, synthetic; legacy flir/usb)
│   ├── ui/                  # Active PyQt6 UI rewrite
│   ├── widgets/             # Legacy PyQt5-era widgets (deprecated; excluded from Ruff/Pyrefly)
│   └── resources/           # Packaged icons and static assets
└── tests/                   # Headless pytest suite (+ optional @pytest.mark.hardware tests)
```

## Dependencies and Where to Put Packages

Runtime packages—including the GUI stack—are required dependencies in
[`pyproject.toml`](../pyproject.toml), while `src/frheed/core/` stays decoupled from Qt and camera
SDKs so analysis logic remains headlessly testable:

| Section in `pyproject.toml` | Purpose | Rules |
| :--- | :--- | :--- |
| `[project].dependencies` | Runtime core, GUI, and USB capture (`numpy`, `scipy`, `platformdirs`, `PyQt6`, `pyqtgraph`, `matplotlib`, `attrs`, `opencv-python`) | Required for the desktop application. Keep Qt/UI imports out of `frheed.core` and avoid camera-vendor binaries here. |
| `[dependency-groups].dev` | Test, lint, and type-check tools (`pytest`, `pytest-cov`, `ruff`, `pyrefly`) | Installed automatically by `uv sync`. Do not add `uv` itself here. |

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
  `src/frheed/widgets`, `src/frheed/cameras/flir`, and `src/frheed/cameras/usb` are excluded
  during migration.
- **Pyrefly** ([`pyrefly.toml`](../pyrefly.toml)): Strict static type checking on active packages
  and `tests/`; excludes legacy `widgets/`, `cameras/flir/`, and `cameras/usb/`.
- **pytest** ([`pytest.toml`](../pytest.toml)): Tests requiring physical cameras must use
  `@pytest.mark.hardware` so default CI runs (`-m "not hardware"`) stay deterministic on Ubuntu
  and Windows across Python 3.12 and 3.14.

## Git Hooks

A versioned [`pre-push`](../.githooks/pre-push) hook mirrors CI's `lint` job (`ruff format --check`,
`ruff check .`, and `pyrefly check`) without running tests. Enable it once per clone:

```bash
git config core.hooksPath .githooks
```

Bypass once when needed with `git push --no-verify`.
