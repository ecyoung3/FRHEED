# Contributing

FRHEED uses [`uv`][uv], [`ruff`][ruff] ([`ruff.toml`](ruff.toml)), [`pyrefly`][pyrefly]
([`pyrefly.toml`](pyrefly.toml)), and [`pytest`][pytest] ([`pytest.toml`](pytest.toml)), following
the Google Python Style Guide with strict type annotations and a 100-character line limit. See
[`docs/project-structure.md`](docs/project-structure.md) for layout, dependency boundaries, and
legacy exclusions.

Most MBE labs run Windows 10/11, so Windows compatibility is important, while keeping the core
codebase cross-platform for Linux and macOS.

## Setup

Python `>=3.12` is supported (`.python-version` defaults to `3.14`). From the repository root:

```console
uv sync                  # headless core + dev tools (editable install)
uv sync --extra all      # include optional gui (PyQt6/pyqtgraph) and usb (OpenCV) extras
```

After editing dependencies in `pyproject.toml`, update [`uv.lock`](uv.lock) with `uv lock` (or
`uv lock --upgrade-package <name>`) and `uv sync`.

## Checks

Run the same checks enforced by [CI](.github/workflows/ci.yml):

```console
uv run ruff format --check
uv run ruff check .
uv run pyrefly check
uv run pytest -m "not hardware"
```

Tests requiring a physical camera are marked `@pytest.mark.hardware` and skipped in CI; run them
locally with `uv run pytest -m hardware`.


[uv]: https://docs.astral.sh/uv/
[ruff]: https://docs.astral.sh/ruff/
[pyrefly]: https://pyrefly.org/
[pytest]: https://docs.pytest.org/
