"""Minimal package smoke test for CI verification."""

from __future__ import annotations

import frheed


def test_package_exposes_version() -> None:
    assert isinstance(frheed.__version__, str)
    assert frheed.__version__
