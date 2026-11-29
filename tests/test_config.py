"""Unit tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from singleview3d.utils.config import ConfigError, load_config, validate_config


def test_load_default_config() -> None:
    """Default config/settings.yaml loads and passes validation."""
    cfg = load_config()
    assert cfg.camera.model == "Intel RealSense D455f"
    assert cfg.camera.rgb_width > 0
    assert cfg.camera.rgb_height > 0
    assert cfg.camera.fps > 0
    assert cfg.camera.depth_scale > 0
    assert cfg.cpu.device == "cpu"
    assert cfg.cpu.num_threads >= 1
    assert cfg.logging.level in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def test_load_missing_config_raises(tmp_path: Path) -> None:
    """Missing config path raises FileNotFoundError."""
    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError):
        load_config(missing)


def test_invalid_yaml_raises_config_error(tmp_path: Path) -> None:
    """Malformed YAML raises ConfigError."""
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("camera: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_file)


def test_non_cpu_device_rejected() -> None:
    """Non-CPU device setting is rejected under CPU-only constraint."""
    raw = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "config" / "settings.yaml").read_text(
            encoding="utf-8"
        )
    )
    raw["cpu"]["device"] = "cuda"
    with pytest.raises(ConfigError, match="cpu"):
        validate_config(raw)


def test_invalid_fps_rejected() -> None:
    """Zero or negative FPS raises ConfigError."""
    raw = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "config" / "settings.yaml").read_text(
            encoding="utf-8"
        )
    )
    raw["camera"]["fps"] = 0
    with pytest.raises(ConfigError, match="camera.fps"):
        validate_config(raw)


def test_invalid_log_level_rejected() -> None:
    """Unsupported log level raises ConfigError."""
    raw = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "config" / "settings.yaml").read_text(
            encoding="utf-8"
        )
    )
    raw["logging"]["level"] = "VERBOSE"
    with pytest.raises(ConfigError, match="logging.level"):
        validate_config(raw)
