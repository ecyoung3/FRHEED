"""Lazy directory paths and TOML/legacy-JSON configuration persistence.

Importing this module performs NO filesystem mutations (no eager ``os.makedirs``).
"""

from __future__ import annotations

import ast
import json
import math
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import platformdirs

if TYPE_CHECKING:
    import os

_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def get_data_dir(
    user: str | None = None,
    experiment: str | None = None,
    *,
    create: bool = False,
) -> Path:
    """Return the FRHEED data directory (optionally scoped by user/experiment).

    Directories are created on disk only when ``create=True``.
    """
    path = Path.home() / "FRHEED"
    if user is not None:
        path = path / user
    if experiment is not None:
        path = path / experiment
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_config_dir(*, create: bool = False) -> Path:
    """Return the platform-specific FRHEED configuration directory."""
    path = Path(platformdirs.user_config_dir()) / "FRHEED"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_log_dir(*, create: bool = False) -> Path:
    """Return the platform-specific FRHEED log directory."""
    path = Path(platformdirs.user_log_dir()) / "FRHEED"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def _format_toml_key(key: str) -> str:
    if _BARE_KEY_RE.match(key):
        return key
    return _format_toml_string(key)


def _format_toml_string(value: str) -> str:
    out: list[str] = ['"']
    for ch in value:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\f":
            out.append("\\f")
        elif ch == "\r":
            out.append("\\r")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04x}")
        else:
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
    """Serialize a mapping into a valid TOML document string."""
    lines: list[str] = []
    _emit_table(lines, data)
    return "\n".join(lines) + ("\n" if lines else "")


def loads_toml(text: str) -> dict[str, Any]:
    """Parse a TOML string into a Python dictionary."""
    result: dict[str, Any] = tomllib.loads(text)
    return result


def save_config_toml(
    config: Mapping[str, Any],
    path: str | os.PathLike[str],
) -> Path:
    """Serialize ``config`` as TOML and write it to ``path`` (creating parents if needed)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    content = dumps_toml(config)
    target.write_text(content, encoding="utf-8")
    return target


def load_config_toml(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and parse a TOML configuration file from ``path``."""
    target = Path(path)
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
    """Load a legacy FRHEED ``*_settings.json`` file (or plain JSON config dict)."""
    target = Path(path)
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
    """Load configuration from either a ``.toml`` or legacy ``.json`` file."""
    target = Path(path)
    if target.suffix.lower() == ".json":
        return load_legacy_json_config(target)
    return load_config_toml(target)
