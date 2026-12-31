# FRHEED Repository Notes for Agents

See [`docs/project-structure.md`](docs/project-structure.md) for the full layout and dependency map.

- **Environment & tooling:** Managed with `uv` and `uv_build` (`.python-version` = `3.14`, `requires-python = ">=3.12"`, lockfile `uv.lock`). Package config lives in `pyproject.toml`; tool configs live in `ruff.toml`, `pyrefly.toml`, and `pytest.toml`.
- **Style & typing:** Follow the Google Python Style Guide (`ruff.toml` enforces Google docstrings, required type annotations, lazy `%s` logging, `pathlib`, and 100-char lines). Strict static typing is enforced with `pyrefly`.
- **Dependency boundaries:** Runtime dependencies (including the PyQt6/pyqtgraph GUI stack and OpenCV) live in `[project].dependencies`, and dev tools live in `[dependency-groups].dev`. Keep `src/frheed/core/` free of UI/Qt and hardware-SDK imports so core logic stays decoupled and headlessly testable. Do not add `PySpin` — FLIR cameras use `SpinnakerC` via `ctypes`.
- **Legacy exclusions:** `src/frheed/widgets/`, `src/frheed/cameras/flir/`, and `src/frheed/cameras/usb/` are excluded from Ruff/Pyrefly during migration.
- **Checks before committing:** Run `uv run ruff format --check`, `uv run ruff check .`, `uv run pyrefly check`, and `uv run pytest -m "not hardware"`. Mark any test needing physical camera hardware with `@pytest.mark.hardware`. A versioned `.githooks/pre-push` hook runs the three lightweight lint/type checks automatically before pushes when enabled via `git config core.hooksPath .githooks`.
