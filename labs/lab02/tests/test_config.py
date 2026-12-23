"""Unit tests for L0 configuration loading and validation."""

from pathlib import Path

import pytest

from src.utils.config import AppConfig, DataConfig, ProjectMetaConfig, TrainingConfig, load_config, validate_config
from src.utils.errors import ArtifactMissingError, ConfigError


def test_load_default_config() -> None:
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "default_config.yaml"
    cfg = load_config(cfg_path)
    assert isinstance(cfg, AppConfig)
    assert round(cfg.data.train_ratio + cfg.data.val_ratio + cfg.data.test_ratio, 6) == 1.0
    assert cfg.data.train_ratio == 0.8
    assert cfg.data.val_ratio == 0.0
    assert cfg.data.test_ratio == 0.2
    assert cfg.training.seed >= 0


def test_load_missing_config_raises() -> None:
    with pytest.raises(ArtifactMissingError):
        load_config("config/does_not_exist.yaml")


def test_validate_config_rejects_bad_split_ratios() -> None:
    bad_cfg = AppConfig(data=DataConfig(train_ratio=0.7, val_ratio=0.2, test_ratio=0.2))
    with pytest.raises(ConfigError):
        validate_config(bad_cfg)


def test_validate_config_rejects_invalid_mode_and_seed() -> None:
    with pytest.raises(ConfigError):
        validate_config(AppConfig(project=ProjectMetaConfig(mode="invalid")))
    with pytest.raises(ConfigError):
        validate_config(AppConfig(training=TrainingConfig(seed=-1)))
