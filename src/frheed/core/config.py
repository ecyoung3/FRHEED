"""Lazy directory paths and TOML/legacy-JSON configuration persistence.

Importing this module performs no filesystem directory creation side effects.
"""

import ast
import json
import math
import os
import pathlib
import re
import tomllib
from collections.abc import Mapping
from typing import Any

import platformdirs

APP_NAME: str = "FRHEED"

_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_ASCII_CONTROL_MAX = 0x20
_ASCII_DEL = 0x7F


def get_data_dir(
    user: str | None = None,
    experiment: str | None = None,
    *,
    create: bool = False,
) -> pathlib.Path:
    """Return the FRHEED data directory, optionally scoped by user and experiment.

    Args:
        user: Optional user subdirectory name.
        experiment: Optional experiment subdirectory name.
        create: If True, create the directory (and parents) on disk.

    Returns:
        Resolved path to the data directory.
    """
    path = pathlib.Path.home() / APP_NAME
    if user is not None:
        path = path / user
    if experiment is not None:
        path = path / experiment
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_config_dir(*, create: bool = False) -> pathlib.Path:
    """Return the platform-specific FRHEED configuration directory.

    Args:
        create: If True, create the directory (and parents) on disk.

    Returns:
        Platform-specific configuration directory path.
    """
    path = pathlib.Path(platformdirs.user_config_dir()) / APP_NAME
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_log_dir(*, create: bool = False) -> pathlib.Path:
    """Return the platform-specific FRHEED log directory.

    Args:
        create: If True, create the directory (and parents) on disk.

    Returns:
        Platform-specific log directory path.
    """
    path = pathlib.Path(platformdirs.user_log_dir()) / APP_NAME
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def _format_toml_key(key: str) -> str:
    if _BARE_KEY_RE.match(key):
        return key
    return _format_toml_string(key)


def _format_toml_string(value: str) -> str:
    """Escape a Python string as a TOML basic string (stdlib ``tomllib`` is read-only)."""
    out: list[str] = ['"']
    for ch in value:
        match ch:
            case "\\":
                out.append("\\\\")
            case '"':
                out.append('\\"')
            case "\b":
                out.append("\\b")
            case "\t":
                out.append("\\t")
            case "\n":
                out.append("\\n")
            case "\f":
                out.append("\\f")
            case "\r":
                out.append("\\r")
            case _ if ord(ch) < _ASCII_CONTROL_MAX or ord(ch) == _ASCII_DEL:
                out.append(f"\\u{ord(ch):04x}")
            case _:
                out.append(ch)
    out.append('"')
    return "".join(out)


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        rendered = repr(value)
        if "." not in rendered and "e" not in rendered and "E" not in rendered:
            rendered += ".0"
        return rendered
    if isinstance(value, str):
        return _format_toml_string(value)
    if isinstance(value, list | tuple):
        items = ", ".join(_format_toml_value(item) for item in value)
        return f"[{items}]"
    if isinstance(value, Mapping):
        pairs = ", ".join(
            f"{_format_toml_key(str(k))} = {_format_toml_value(v)}" for k, v in value.items()
        )
        return f"{{ {pairs} }}"
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def _emit_table(
    lines: list[str],
    table: Mapping[str, Any],
    prefix: tuple[str, ...] = (),
) -> None:
    scalars: list[tuple[str, Any]] = []
    subtables: list[tuple[str, Mapping[str, Any]]] = []
    for key, val in table.items():
        if val is None:
            continue
        if isinstance(val, Mapping):
            subtables.append((key, val))
        else:
            scalars.append((key, val))

    if prefix and (scalars or not subtables):
        header = ".".join(_format_toml_key(part) for part in prefix)
        if lines:
            lines.append("")
        lines.append(f"[{header}]")

    for key, val in scalars:
        lines.append(f"{_format_toml_key(key)} = {_format_toml_value(val)}")

    for key, subtable in subtables:
        _emit_table(lines, subtable, prefix=(*prefix, key))


def dumps_toml(data: Mapping[str, Any]) -> str:
    """Serialize a mapping into a valid TOML document string.

    Args:
        data: Nested configuration mapping with TOML-compatible values.

    Returns:
        TOML-formatted string (terminated with a trailing newline when non-empty).

    Raises:
        TypeError: If ``data`` contains a value type that cannot be encoded in TOML.
    """
    lines: list[str] = []
    _emit_table(lines, data)
    return "\n".join(lines) + ("\n" if lines else "")


def loads_toml(text: str) -> dict[str, Any]:
    """Parse a TOML string into a Python dictionary.

    Args:
        text: TOML document text.

    Returns:
        Parsed configuration dictionary.
    """
    result: dict[str, Any] = tomllib.loads(text)
    return result


def save_config_toml(
    config: Mapping[str, Any],
    path: str | os.PathLike[str],
) -> pathlib.Path:
    """Serialize ``config`` as TOML and write it to ``path`` (creating parents if needed).

    Args:
        config: Nested configuration mapping to persist.
        path: Destination file path.

    Returns:
        Resolved ``pathlib.Path`` written to disk.
    """
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    content = dumps_toml(config)
    target.write_text(content, encoding="utf-8")
    return target


def load_config_toml(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and parse a TOML configuration file from ``path``.

    Args:
        path: Path to a ``.toml`` configuration file.

    Returns:
        Parsed configuration dictionary.
    """
    target = pathlib.Path(path)
    return loads_toml(target.read_text(encoding="utf-8"))


def _coerce_legacy_entry(entry: Any) -> Any:
    if not isinstance(entry, Mapping) or "value" not in entry or "type" not in entry:
        return entry
    raw_value = entry["value"]
    type_name = str(entry["type"])
    if not isinstance(raw_value, str):
        return raw_value
    if type_name in ("str", "string"):
        return raw_value
    if type_name in ("bool", "int", "float"):
        return ast.literal_eval(raw_value)
    try:
        return ast.literal_eval(raw_value)
    except (ValueError, SyntaxError):
        return raw_value


def load_legacy_json_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a legacy FRHEED ``*_settings.json`` file (or plain JSON config dict).

    Args:
        path: Path to a JSON configuration file.

    Returns:
        Coerced configuration dictionary.

    Raises:
        ValueError: If the top-level JSON value is not a JSON object.
    """
    target = pathlib.Path(path)
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected top-level JSON object in {target}, got {type(raw).__name__}")

    result: dict[str, Any] = {}
    for group_name, group_val in raw.items():
        if isinstance(group_val, dict):
            result[group_name] = {
                key: _coerce_legacy_entry(info) for key, info in group_val.items()
            }
        else:
            result[group_name] = group_val
    return result


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load configuration from either a ``.toml`` or legacy ``.json`` file.

    Args:
        path: Path to a ``.toml`` or ``.json`` configuration file.

    Returns:
        Parsed configuration dictionary.
    """
    target = pathlib.Path(path)
    if target.suffix.lower() == ".json":
        return load_legacy_json_config(target)
    return load_config_toml(target)
