"""General GUI and legacy settings utility functions for FRHEED."""

import json
import pathlib
import sys
from typing import Any

import numpy as np
import numpy.typing as npt
from PyQt6 import QtCore, QtGui, QtWidgets

from frheed import constants, settings
from frheed.core import config, formatting

snip_lists = formatting.snip_arrays
unit_string = formatting.unit_string


def fit_screen(widget: QtWidgets.QWidget, scale: float = 0.5) -> None:
    """Resize and center a widget on the primary screen.

    Args:
        widget: Target Qt widget.
        scale: Fraction of the available screen width and height to occupy.
    """
    screen = widget.screen() or QtWidgets.QApplication.primaryScreen()
    if screen is None:
        return

    available_geometry = screen.availableGeometry()
    tot_w, tot_h = available_geometry.width(), available_geometry.height()

    w, h = int(tot_w * scale), int(tot_h * scale)
    widget.resize(w, h)

    dx, dy = int((tot_w - w) / 2), int((tot_h - h) / 2)
    widget.move(dx, dy)


def get_icon(name: str) -> QtGui.QIcon:
    """Load an icon from the packaged icons directory as a ``QIcon``.

    Args:
        name: Icon filename stem without ``.ico`` extension.

    Returns:
        Loaded ``QtGui.QIcon``.
    """
    return QtGui.QIcon(str(pathlib.Path(constants.ICONS_DIR) / f"{name}.ico"))


def test_widget(
    widget_class: type[Any],
    *,
    block: bool = False,
    **kwargs: Any,
) -> tuple[QtWidgets.QWidget, QtWidgets.QApplication | QtCore.QCoreApplication]:
    """Instantiate a widget class and optionally run a blocking Qt event loop.

    Args:
        widget_class: ``QWidget`` subclass to instantiate.
        block: If True, enter the Qt event loop and exit the process when closed.
        **kwargs: Keyword arguments forwarded to ``widget_class``.

    Returns:
        Tuple ``(widget, app)`` for the instantiated widget and Qt application.
    """
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["FRHEED"])
    if isinstance(app, QtWidgets.QApplication):
        app.setStyle(settings.APP_STYLE)
        app.lastWindowClosed.connect(app.quit)

    widget: QtWidgets.QWidget = widget_class(**kwargs)
    widget.setWindowIcon(get_icon("FRHEED"))
    widget.setWindowTitle(widget.__class__.__name__)
    fit_screen(widget)
    widget.show()

    if block:
        sys.exit(app.exec())

    return (widget, app)


def save_settings(
    settings_dict: dict[str, dict[str, bool | str | float | int]],
    name: str,
) -> None:
    """Save a dictionary of settings to a legacy ``.json`` file in ``CONFIG_DIR``.

    Args:
        settings_dict: Nested mapping of ``{group_name: {setting_name: value}}``.
        name: Prefix for the output ``<name>_settings.json`` file.
    """
    config_dir = pathlib.Path(constants.CONFIG_DIR)
    config_dir.mkdir(parents=True, exist_ok=True)
    serialized: dict[str, dict[str, Any]] = {}
    for group_name, setting_dict in settings_dict.items():
        serialized[group_name] = {}
        for setting, value in setting_dict.items():
            serialized[group_name][setting] = {"value": value, "type": type(value).__name__}

    path = config_dir / f"{name}_settings.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(serialized, f, indent="\t")


def load_settings(name: str) -> dict[str, dict[str, bool | str | float | int]]:
    """Load a legacy ``.json`` settings file from ``CONFIG_DIR``.

    Args:
        name: Prefix of the ``<name>_settings.json`` file to load.

    Returns:
        Parsed settings dictionary.
    """
    path = pathlib.Path(constants.CONFIG_DIR) / f"{name}_settings.json"
    return config.load_legacy_json_config(path)


def sample_array(
    w: int = 2048,
    h: int = 1536,
    channels: int = 3,
    dtype: str = "uint8",
) -> npt.NDArray[Any]:
    """Generate a random sample numpy image array.

    Args:
        w: Image width in pixels.
        h: Image height in pixels.
        channels: Number of channels (``1`` produces a 2D array; ``> 1`` produces 3D).
        dtype: NumPy dtype name for the returned array.

    Returns:
        Random image array scaled to ``[0, 255)`` cast to ``dtype``.
    """
    shape: tuple[int, ...] = (h, w, channels) if channels > 1 else (h, w)
    rng = np.random.default_rng()
    return (rng.random(shape) * 255).astype(dtype)


def get_qcolor(color: str | tuple[int, ...] | QtGui.QColor) -> QtGui.QColor:
    """Create a ``QColor`` from a name/hex string, RGB(A) tuple, or existing ``QColor``.

    Args:
        color: Color name/hex string, integer RGB(A) tuple, or ``QtGui.QColor``.

    Returns:
        Constructed ``QtGui.QColor``.

    Raises:
        TypeError: If ``color`` is not a supported type.
    """
    if isinstance(color, str):
        return QtGui.QColor(color)
    if isinstance(color, tuple):
        return QtGui.QColor(*color)
    if isinstance(color, QtGui.QColor):
        return color
    raise TypeError(f"Unsupported color type {type(color)}")


def get_qpen(
    color: str | tuple[int, ...] | QtGui.QColor,
    *,
    cosmetic: bool = True,
) -> QtGui.QPen:
    """Create a ``QPen`` with the specified color.

    Args:
        color: Pen color as name/hex string, RGB(A) tuple, or ``QtGui.QColor``.
        cosmetic: If True, keep pen width independent of view transformations.

    Returns:
        Configured ``QtGui.QPen``.
    """
    pen = QtGui.QPen(get_qcolor(color))
    pen.setCosmetic(cosmetic)
    return pen


__all__ = [
    "fit_screen",
    "get_icon",
    "get_qcolor",
    "get_qpen",
    "load_settings",
    "sample_array",
    "save_settings",
    "snip_lists",
    "test_widget",
    "unit_string",
]
