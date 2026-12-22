"""Unit tests for ``frheed.core.image``, ``formatting``, ``config``, and zero-UI isolation."""

from __future__ import annotations

import ast
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from frheed.core.config import (
    dumps_toml,
    get_config_dir,
    get_data_dir,
    get_log_dir,
    load_config,
    load_config_toml,
    load_legacy_json_config,
    loads_toml,
    save_config_toml,
)
from frheed.core.formatting import snip_arrays, unit_string
from frheed.core.image import (
    apply_colormap_lut,
    build_colormap_lut,
    get_image_shape,
    list_builtin_colormaps,
    normalize_uint8,
    to_grayscale,
)


def test_image_shape_and_grayscale_conversion() -> None:
    gray = np.zeros((60, 100), dtype=np.uint8)
    assert get_image_shape(gray) == (60, 100, 1)
    assert to_grayscale(gray) is gray

    # Pure red pixel in RGB -> luminance 0.299 * 255 ~= 76
    rgb = np.zeros((10, 20, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255
    g_rgb = to_grayscale(rgb, bgr=False)
    assert g_rgb.shape == (10, 20)
    assert g_rgb.dtype == np.uint8
    assert int(g_rgb[0, 0]) == 76

    # Same array interpreted as BGR -> blue channel luminance 0.114 * 255 ~= 29
    g_bgr = to_grayscale(rgb, bgr=True)
    assert int(g_bgr[0, 0]) == 29

    # 1D and 4D raise TypeError
    with pytest.raises(TypeError):
        get_image_shape(np.zeros(10))
    with pytest.raises(TypeError):
        get_image_shape(np.zeros((2, 3, 4, 5)))


def test_normalize_uint8_safe_and_non_mutating() -> None:
    # Float32 array must NOT be mutated in place
    src = np.array([[0.0, 0.5], [1.0, 2.0]], dtype=np.float32)
    snapshot = src.copy()
    out = normalize_uint8(src)
    assert np.array_equal(src, snapshot)
    assert out.dtype == np.uint8
    assert out[0, 0] == 0
    assert out[1, 1] == 255

    # All-zero and constant arrays return zeros with zero warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        zeros_out = normalize_uint8(np.zeros((16, 24), dtype=np.float32))
        const_out = normalize_uint8(np.full((16, 24), 42.0, dtype=np.float64))
    assert np.all(zeros_out == 0)
    assert np.all(const_out == 0)

    # uint8 input returns an independent copy
    u8 = np.array([[10, 200]], dtype=np.uint8)
    u8_out = normalize_uint8(u8)
    assert np.array_equal(u8_out, u8)
    u8_out[0, 0] = 99
    assert u8[0, 0] == 10


def test_colormap_lut_caching_and_application() -> None:
    lut1 = build_colormap_lut("viridis")
    lut2 = build_colormap_lut("viridis")
    assert lut1 is lut2
    assert lut1.shape == (256, 3)
    assert lut1.flags.writeable is False

    ramp = np.tile(np.arange(256, dtype=np.uint8), (8, 1))
    for cmap_name in list_builtin_colormaps():
        rgb = apply_colormap_lut(ramp, cmap_name, bgr=False)
        bgr = apply_colormap_lut(ramp, cmap_name, bgr=True)
        assert rgb.shape == (8, 256, 3)
        assert rgb.dtype == np.uint8
        assert np.array_equal(bgr, rgb[:, :, ::-1])

    with pytest.raises(ValueError, match="Unknown built-in colormap"):
        build_colormap_lut("nonexistent_cmap")


def test_unit_string_precision_zero_and_si_prefixes() -> None:
    assert unit_string(12.34, "Hz", precision=0) == "12 Hz"
    assert unit_string(50.4, "%", precision=0) == "50%"
    assert unit_string(3_000_000, "µm", precision=0) == "3 m"
    assert unit_string(0.005, "s", precision=1) == "5.0 ms"
    assert unit_string(0.0005, "s", precision=0) == "500 µs"
    assert unit_string(-2500.0, "m", precision=1) == "-2.5 km"
    assert unit_string(0.0, "m", precision=2) == "0.00 m"
    assert unit_string(-0.0, "m", precision=2) == "0.00 m"
    assert unit_string(42.7, None, precision=0) == "43"
    assert unit_string(0.85, "ML/s", precision=2) == "0.85 ML/s"
    assert unit_string(float("nan"), "Hz") == "nan Hz"


def test_snip_arrays() -> None:
    a = np.arange(10)
    b = [1, 2, 3, 4]
    a_s, b_s = snip_arrays(a, b)
    assert a_s.tolist() == [0, 1, 2, 3]
    assert b_s.tolist() == [1, 2, 3, 4]
    assert snip_arrays() == []


def test_config_lazy_dirs_and_toml_legacy_json_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))

    # create=False must NOT touch the filesystem
    data_dir = get_data_dir(user="alice", experiment="run1", create=False)
    assert data_dir == fake_home / "FRHEED" / "alice" / "run1"
    assert not data_dir.exists()

    # create=True creates lazily
    created = get_data_dir(user="alice", experiment="run1", create=True)
    assert created.is_dir()

    # Config and log dirs return Path objects
    assert isinstance(get_config_dir(create=False), Path)
    assert isinstance(get_log_dir(create=False), Path)

    # TOML round-trip with nested tables, quotes, backslashes, bools, floats, ints, lists
    payload = {
        "app": {
            "theme": "dark",
            "fps": 30,
            "gain_db": 2.5,
            "auto_exposure": False,
            "path": r'C:\Data\RHEED\"run1"',
            "rois": [10, 20, 30],
        },
        "camera.primary": {
            "exposure_us": 1500.0,
            "enabled": True,
        },
    }
    toml_text = dumps_toml(payload)
    assert loads_toml(toml_text) == payload

    toml_path = tmp_path / "nested" / "frheed_config.toml"
    save_config_toml(payload, toml_path)
    assert load_config_toml(toml_path) == payload
    assert load_config(toml_path) == payload

    # Legacy FRHEED typed JSON reader compatibility
    legacy_json = {
        "Exposure": {
            "ExposureAuto": {"value": "Off", "type": "str"},
            "ExposureTime": {"value": "1250.5", "type": "float"},
            "GainAuto": {"value": "False", "type": "bool"},
            "Binning": {"value": 2, "type": "int"},
        }
    }
    json_path = tmp_path / "camera_settings.json"
    json_path.write_text(json.dumps(legacy_json), encoding="utf-8")
    loaded_legacy = load_legacy_json_config(json_path)
    assert loaded_legacy == {
        "Exposure": {
            "ExposureAuto": "Off",
            "ExposureTime": 1250.5,
            "GainAuto": False,
            "Binning": 2,
        }
    }
    assert load_config(json_path) == loaded_legacy


def test_frheed_core_has_zero_ui_or_hardware_imports() -> None:
    """Enforce architectural invariant: no Qt, Matplotlib, OpenCV, or camera SDKs in core."""
    forbidden = {"PyQt6", "PyQt5", "PySide6", "pyqtgraph", "matplotlib", "cv2", "PySpin"}
    core_dir = Path(__file__).resolve().parents[2] / "src" / "frheed" / "core"
    py_files = list(core_dir.glob("*.py"))
    assert len(py_files) >= 8

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"{py_file.name} imports forbidden {top!r}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"{py_file.name} imports forbidden {top!r}"
