"""Unit tests for ``frheed.core.image``, ``formatting``, and ``config``."""

import json
import pathlib
import warnings

import numpy as np
import pytest

from frheed.core import config, formatting, image


def test_image_shape_and_grayscale_conversion() -> None:
    gray = np.zeros((60, 100), dtype=np.uint8)
    assert image.get_image_shape(gray) == (60, 100, 1)
    assert image.to_grayscale(gray) is gray

    rgb = np.zeros((10, 20, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255
    g_rgb = image.to_grayscale(rgb, bgr=False)
    assert g_rgb.shape == (10, 20)
    assert g_rgb.dtype == np.uint8
    assert int(g_rgb[0, 0]) == 76

    g_bgr = image.to_grayscale(rgb, bgr=True)
    assert int(g_bgr[0, 0]) == 29

    with pytest.raises(TypeError):
        image.get_image_shape(np.zeros(10))
    with pytest.raises(TypeError):
        image.get_image_shape(np.zeros((2, 3, 4, 5)))


def test_normalize_uint8_safe_and_non_mutating() -> None:
    src = np.array([[0.0, 0.5], [1.0, 2.0]], dtype=np.float32)
    snapshot = src.copy()
    out = image.normalize_uint8(src)
    assert np.array_equal(src, snapshot)
    assert out.dtype == np.uint8
    assert out[0, 0] == 0
    assert out[1, 1] == 255

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        zeros_out = image.normalize_uint8(np.zeros((16, 24), dtype=np.float32))
        const_out = image.normalize_uint8(np.full((16, 24), 42.0, dtype=np.float64))
    assert np.all(zeros_out == 0)
    assert np.all(const_out == 0)

    u8 = np.array([[10, 200]], dtype=np.uint8)
    u8_out = image.normalize_uint8(u8)
    assert np.array_equal(u8_out, u8)
    u8_out[0, 0] = 99
    assert u8[0, 0] == 10


def test_colormap_lut_caching_and_application() -> None:
    lut1 = image.build_colormap_lut("viridis")
    lut2 = image.build_colormap_lut("viridis")
    assert lut1 is lut2
    assert lut1.shape == (256, 3)
    assert lut1.flags.writeable is False

    ramp = np.tile(np.arange(256, dtype=np.uint8), (8, 1))
    for cmap_name in image.list_builtin_colormaps():
        rgb = image.apply_colormap_lut(ramp, cmap_name, bgr=False)
        bgr = image.apply_colormap_lut(ramp, cmap_name, bgr=True)
        assert rgb.shape == (8, 256, 3)
        assert rgb.dtype == np.uint8
        assert np.array_equal(bgr, rgb[:, :, ::-1])

    with pytest.raises(ValueError, match="Unknown built-in colormap"):
        image.build_colormap_lut("nonexistent_cmap")


@pytest.mark.parametrize(
    ("value", "unit", "precision", "expected"),
    [
        (12.34, "Hz", 0, "12 Hz"),
        (50.4, "%", 0, "50%"),
        (3_000_000, "µm", 0, "3 m"),
        (0.005, "s", 1, "5.0 ms"),
        (0.0005, "s", 0, "500 µs"),
        (-2500.0, "m", 1, "-2.5 km"),
        (0.0, "m", 2, "0.00 m"),
        (-0.0, "m", 2, "0.00 m"),
        (42.7, None, 0, "43"),
        (0.85, "ML/s", 2, "0.85 ML/s"),
        (np.nan, "Hz", 2, "nan Hz"),
    ],
)
def test_unit_string_precision_zero_and_si_prefixes(
    value: float,
    unit: str | None,
    precision: int | None,
    expected: str,
) -> None:
    assert formatting.unit_string(value, unit, precision=precision) == expected


def test_snip_arrays() -> None:
    a = np.arange(10)
    b = [1, 2, 3, 4]
    a_s, b_s = formatting.snip_arrays(a, b)
    assert a_s.tolist() == [0, 1, 2, 3]
    assert b_s.tolist() == [1, 2, 3, 4]
    assert formatting.snip_arrays() == []


def test_config_lazy_dirs_and_toml_legacy_json_roundtrip(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    monkeypatch.setattr(pathlib.Path, "home", staticmethod(lambda: fake_home))

    data_dir = config.get_data_dir(user="alice", experiment="run1", create=False)
    assert data_dir == fake_home / config.APP_NAME / "alice" / "run1"
    assert not data_dir.exists()

    created = config.get_data_dir(user="alice", experiment="run1", create=True)
    assert created.is_dir()

    assert isinstance(config.get_config_dir(create=False), pathlib.Path)
    assert isinstance(config.get_log_dir(create=False), pathlib.Path)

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
    toml_text = config.dumps_toml(payload)
    assert config.loads_toml(toml_text) == payload

    toml_path = tmp_path / "nested" / "frheed_config.toml"
    config.save_config_toml(payload, toml_path)
    assert config.load_config_toml(toml_path) == payload
    assert config.load_config(toml_path) == payload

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
    loaded_legacy = config.load_legacy_json_config(json_path)
    assert loaded_legacy == {
        "Exposure": {
            "ExposureAuto": "Off",
            "ExposureTime": 1250.5,
            "GainAuto": False,
            "Binning": 2,
        }
    }
    assert config.load_config(json_path) == loaded_legacy
