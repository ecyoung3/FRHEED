"""Constants and lazy path settings for FRHEED.

Importing this module performs no filesystem directory creation side effects;
directories are created lazily via ``get_data_dir`` or ``frheed.core.config``.
"""

import os
import pathlib

from frheed.core import config

DATA_DIR: str = str(config.get_data_dir(create=False))
CONFIG_DIR: str = f"{config.get_config_dir(create=False)}{os.sep}"
LOG_DIR: str = f"{config.get_log_dir(create=False)}{os.sep}"

_LOCAL_DIR: pathlib.Path = pathlib.Path(__file__).resolve().parent
RESOURCE_DIR: str = str(_LOCAL_DIR / "resources")
ICONS_DIR: str = str(_LOCAL_DIR / "resources" / "icons")
WINDOW_ICON_PATH: str = str(_LOCAL_DIR / "resources" / "icons" / "FRHEED.ico")

# Colors from matplotlib tableau colors.
# TODO(ecyoung3): Move toward configurable color maps and avoid using color codes as
# unique shape/ROI identifiers (frheed.core.roi uses explicit roi_id strings instead).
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
    """Return (and lazily create) a data directory scoped by optional user and experiment.

    Args:
        user: Optional user subdirectory name.
        experiment: Optional experiment subdirectory name.

    Returns:
        String path to the created data directory.
    """
    path = config.get_data_dir(user=user, experiment=experiment, create=True)
    if user is not None or experiment is not None:
        return f"{path}{os.sep}"
    return str(path)
