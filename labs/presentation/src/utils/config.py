"""Configuration schemas and strict validation for L0 Foundation."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Union

from src.utils.errors import ConfigError
from src.utils.io import read_yaml


@dataclass(frozen=True)
class ProjectMetaConfig:
    name: str = "project-skeleton"
    domain: str = "general"
    mode: str = "single"


@dataclass(frozen=True)
class DataConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    target_col: str = "target"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    split_strategy: str = "chronological_or_stratified"


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    deterministic: bool = True
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    early_stopping_patience: int = 10
    device: str = "auto"


@dataclass(frozen=True)
class OutputConfig:
    runs_dir: str = "outputs/runs"
    published_dir: str = "outputs/published"
    models_dir: str = "models"


@dataclass(frozen=True)
class AppConfig:
    project: ProjectMetaConfig = field(default_factory=ProjectMetaConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    outputs: OutputConfig = field(default_factory=OutputConfig)
    domain_params: Dict[str, Any] = field(default_factory=dict)
    models: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_config(cfg: AppConfig) -> None:
    """Validate structural invariants on the loaded configuration."""
    if not cfg.project.name or not isinstance(cfg.project.name, str):
        raise ConfigError("project.name must be a non-empty string.")
    if cfg.project.mode not in {"single", "monorepo"}:
        raise ConfigError(f"project.mode must be 'single' or 'monorepo', got {cfg.project.mode!r}")

    d = cfg.data
    if d.train_ratio <= 0 or d.val_ratio <= 0 or d.test_ratio <= 0:
        raise ConfigError("Split ratios (train, val, test) must all be strictly positive.")
    total_ratio = round(d.train_ratio + d.val_ratio + d.test_ratio, 6)
    if total_ratio != 1.0:
        raise ConfigError(f"Split ratios must sum to 1.0, got {total_ratio}")

    t = cfg.training
    if t.seed < 0:
        raise ConfigError(f"training.seed must be >= 0, got {t.seed}")
    if t.batch_size <= 0:
        raise ConfigError(f"training.batch_size must be > 0, got {t.batch_size}")
    if t.epochs <= 0:
        raise ConfigError(f"training.epochs must be > 0, got {t.epochs}")
    if t.learning_rate <= 0:
        raise ConfigError(f"training.learning_rate must be > 0, got {t.learning_rate}")


def load_config(path: Union[str, Path] = "config/default_config.yaml") -> AppConfig:
    """Load YAML configuration file into validated AppConfig dataclass."""
    raw = read_yaml(path) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Configuration root must be a mapping, got {type(raw).__name__}")

    cfg = AppConfig(
        project=ProjectMetaConfig(**(raw.get("project") or {})),
        data=DataConfig(**(raw.get("data") or {})),
        training=TrainingConfig(**(raw.get("training") or {})),
        outputs=OutputConfig(**(raw.get("outputs") or {})),
        domain_params=dict(raw.get("domain_params") or {}),
        models=dict(raw.get("models") or {}),
    )
    validate_config(cfg)
    return cfg
