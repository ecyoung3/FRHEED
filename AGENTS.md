# FRHEED Repository Notes for Agents

See [`docs/project-structure.md`](docs/project-structure.md) for the full layout and dependency map.

- **Environment & tooling:** Managed with `uv` (`.python-version` = `3.14`, `requires-python = ">=3.12"`, lockfile `uv.lock`). Package config lives in `pyproject.toml`; tool configs live in `ruff.toml`, `pyrefly.toml`, and `pytest.toml`.
- **Style & typing:** Follow the Google Python Style Guide (`ruff.toml` enforces Google docstrings, required type annotations, lazy `%s` logging, `pathlib`, and 100-char lines). Strict static typing is enforced with `pyrefly`.
- **Dependency boundaries:** Keep `[project].dependencies` headless (NumPy/SciPy/platformdirs only). Put UI packages in `[project.optional-dependencies].gui`, OpenCV in `usb`, and dev tools in `[dependency-groups].dev`. Do not add `PySpin` — FLIR cameras use `SpinnakerC` via `ctypes`.
- **Legacy exclusions:** `src/frheed/widgets/`, `src/frheed/cameras/flir/`, `src/frheed/cameras/usb/`, and `*_scratch.py` are excluded from Ruff/Pyrefly during migration.
- **Checks before committing:** Run `uv run ruff format --check`, `uv run ruff check .`, `uv run pyrefly check`, and `uv run pytest -m "not hardware"`. Mark any test needing physical camera hardware with `@pytest.mark.hardware`.
