"""FRHEED: Reflection High-Energy Electron Diffraction analysis toolkit."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("FRHEED")
except PackageNotFoundError:  # pragma: no cover - uninstalled source tree
    __version__ = "0.0.0.dev0"

__all__ = ["__version__"]
