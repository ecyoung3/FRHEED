"""General utility functions for FRHEED."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from frheed.constants import CONFIG_DIR, ICONS_DIR
from frheed.core.config import load_legacy_json_config
from frheed.core.formatting import snip_arrays, unit_string

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from PyQt6.QtCore import QCoreApplication
    from PyQt6.QtGui import QColor, QIcon, QPen
    from PyQt6.QtWidgets import QApplication, QWidget


def fit_screen(widget: QWidget, scale: float = 0.5) -> None:
    """Fit a widget in the center of the primary screen."""
    from PyQt6.QtWidgets import QApplication as _QApplication  # noqa: PLC0415

    screen = widget.screen() or _QApplication.primaryScreen()
    if screen is None:
        return

    available_geometry = screen.availableGeometry()
    tot_w, tot_h = available_geometry.width(), available_geometry.height()

    w, h = int(tot_w * scale), int(tot_h * scale)
    widget.resize(w, h)

    dx, dy = int((tot_w - w) / 2), int((tot_h - h) / 2)
    widget.move(dx, dy)


def get_icon(name: str) -> QIcon:
    """Get the icon with the given name from the icons directory as a ``QIcon``."""
    from PyQt6.QtGui import QIcon as _QIcon  # noqa: PLC0415

    return _QIcon(str(Path(ICONS_DIR) / f"{name}.ico"))


def test_widget(
    widget_class: type[Any],
    block: bool = False,  # noqa: FBT001, FBT002 - legacy public signature
    **kwargs: Any,
) -> tuple[QWidget, QApplication | QCoreApplication]:
    """Instantiate a widget class and optionally run a blocking Qt event loop."""
    from PyQt6.QtWidgets import QApplication as _QApplication  # noqa: PLC0415

    from frheed import settings  # noqa: PLC0415

    app = _QApplication.instance() or _QApplication(["FRHEED"])
    if isinstance(app, _QApplication):
        app.setStyle(settings.APP_STYLE)
        app.lastWindowClosed.connect(app.quit)

    widget: QWidget = widget_class(**kwargs)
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
    """Save a dictionary of settings to a legacy ``.json`` file in ``CONFIG_DIR``."""
    config_dir = Path(CONFIG_DIR)
    config_dir.mkdir(parents=True, exist_ok=True)
    config: dict[str, dict[str, Any]] = {}
    for group_name, setting_dict in settings_dict.items():
        config[group_name] = {}
        for setting, value in setting_dict.items():
            config[group_name][setting] = {"value": value, "type": type(value).__name__}

    path = config_dir / f"{name}_settings.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent="\t")


def load_settings(name: str) -> dict[str, dict[str, bool | str | float | int]]:
    """Load a legacy ``.json`` settings file from ``CONFIG_DIR``."""
    path = Path(CONFIG_DIR) / f"{name}_settings.json"
    return load_legacy_json_config(path)


def sample_array(
    w: int = 2048, h: int = 1536, channels: int = 3, dtype: str = "uint8"
) -> NDArray[Any]:
    """Generate a sample numpy array with the given dimensions and dtype."""
    shape: tuple[int, ...] = (h, w, channels) if channels > 1 else (h, w)
    rng = np.random.default_rng()
    return (rng.random(shape) * 255).astype(dtype)


def get_qcolor(color: str | tuple[int, ...] | QColor) -> QColor:
    """Create a ``QColor`` from a name/hex string, RGB(A) tuple, or existing ``QColor``."""
    from PyQt6.QtGui import QColor as _QColor  # noqa: PLC0415

    if isinstance(color, str):
        return _QColor(color)
    if isinstance(color, tuple):
        return _QColor(*color)
    if isinstance(color, _QColor):
        return color
    raise TypeError(f"Unsupported color type {type(color)}")


def get_qpen(
    color: str | tuple[int, ...] | QColor,
    cosmetic: bool = True,  # noqa: FBT001, FBT002 - legacy public signature
) -> QPen:
    """Create a ``QPen`` with the specified color."""
    from PyQt6.QtGui import QPen as _QPen  # noqa: PLC0415

    pen = _QPen(get_qcolor(color))
    pen.setCosmetic(cosmetic)
    return pen


def snip_lists(*lists: NDArray[np.float64]) -> list[NDArray[np.float64]]:
    """Truncate arrays/lists to the shortest length (delegates to ``snip_arrays``)."""
    return snip_arrays(*lists)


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
