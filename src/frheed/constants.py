"""Constants and lazy path settings for FRHEED.

Importing this module performs no filesystem directory creation side effects;
directories are created lazily via ``get_data_dir`` or ``frheed.core.config``.
"""

from __future__ import annotations

import os
from pathlib import Path

from frheed.core.config import (
    get_config_dir as _core_get_config_dir,
)
from frheed.core.config import (
    get_data_dir as _core_get_data_dir,
)
from frheed.core.config import (
    get_log_dir as _core_get_log_dir,
)

DATA_DIR: str = str(_core_get_data_dir(create=False))
CONFIG_DIR: str = f"{_core_get_config_dir(create=False)}{os.sep}"
LOG_DIR: str = f"{_core_get_log_dir(create=False)}{os.sep}"

_LOCAL_DIR: Path = Path(__file__).resolve().parent
RESOURCE_DIR: str = str(_LOCAL_DIR / "resources")
ICONS_DIR: str = str(_LOCAL_DIR / "resources" / "icons")
WINDOW_ICON_PATH: str = str(_LOCAL_DIR / "resources" / "icons" / "FRHEED.ico")

# Colors from matplotlib tableau colors
COLOR_DICT: dict[str, str] = {
    "blue": "#1f77b4",
    "orange": "#ff7f0e",
    "green": "#2ca02c",
    "red": "#d62728",
    "purple": "#9467bd",
    "brown": "#8c564b",
    "pink": "#e377c2",
    "gray": "#7f7f7f",
    "olive": "#bcbd22",
    "cyan": "#17becf",
}


def get_data_dir(user: str | None = None, experiment: str | None = None) -> str:
    """Return (and lazily create) a data directory scoped by optional user and experiment."""
    path = _core_get_data_dir(user=user, experiment=experiment, create=True)
    if user is not None or experiment is not None:
        return f"{path}{os.sep}"
    return str(path)
