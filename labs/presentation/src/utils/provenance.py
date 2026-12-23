"""Environment snapshot, Git provenance, and immutable run directory management."""

from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Dict, Iterable, Optional, Union

from src.utils.config import AppConfig
from src.utils.errors import ConfigError
from src.utils.io import ensure_dir, write_json, write_yaml

DEFAULT_TRACKED_PACKAGES = (
    "yaml",
    "pytest",
    "packaging",
    "numpy",
    "pandas",
    "sklearn",
    "torch",
    "optuna",
    "matplotlib",
    "fastapi",
    "streamlit",
)


def get_git_commit(cwd: Optional[Union[str, Path]] = None) -> Optional[str]:
    """Retrieve current Git commit hash if inside a repository."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            check=False,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def capture_environment(extra_packages: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Capture runtime interpreter, OS, device, and library versions."""
    pkg_names = list(DEFAULT_TRACKED_PACKAGES)
    if extra_packages:
        for name in extra_packages:
            if name not in pkg_names:
                pkg_names.append(name)

    packages: Dict[str, str] = {}
    for lib in pkg_names:
        try:
            mod = __import__(lib)
            packages[lib] = getattr(mod, "__version__", "installed")
        except ImportError:
            packages[lib] = "not_installed"

    gpu_info: Dict[str, Any] = {"cuda_available": False}
    try:
        import torch
        if torch.cuda.is_available():
            gpu_info = {
                "cuda_available": True,
                "device_name": torch.cuda.get_device_name(0),
                "device_count": torch.cuda.device_count(),
                "cuda_version": torch.version.cuda,
            }
    except Exception:
        pass

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "os_name": os.name,
        "gpu": gpu_info,
        "packages": packages,
        "git_commit": get_git_commit(),
    }


class RunContext:
    """Manages an immutable experiment run folder and structured subdirectories."""

    def __init__(self, run_dir: Union[str, Path], run_id: str) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.eda_dir = self.run_dir / "eda"
        self.data_dir = self.run_dir / "data"
        self.preprocessing_dir = self.run_dir / "preprocessing"
        self.models_dir = self.run_dir / "models"
        self.tuning_dir = self.run_dir / "tuning"
        self.predictions_dir = self.run_dir / "predictions"
        self.metrics_dir = self.run_dir / "metrics"
        self.plots_dir = self.run_dir / "plots"
        self.logs_dir = self.run_dir / "logs"
        self._extra: Dict[str, Any] = {}

    def init_layout(self) -> None:
        """Create structured subdirectories inside the run directory."""
        for d in (
            self.run_dir,
            self.eda_dir,
            self.data_dir,
            self.preprocessing_dir,
            self.models_dir,
            self.tuning_dir,
            self.predictions_dir,
            self.metrics_dir,
            self.plots_dir,
            self.logs_dir,
        ):
            ensure_dir(d)

    def record(self, key: str, value: Any) -> None:
        """Record metadata key-value and persist provenance.json."""
        self._extra[key] = value
        self.save_provenance()

    def save_environment(self, extra_packages: Optional[Iterable[str]] = None) -> Path:
        """Write environment_snapshot.json into the run root."""
        env_data = capture_environment(extra_packages=extra_packages)
        return write_json(self.run_dir / "environment_snapshot.json", env_data)

    def save_provenance(self, meta: Optional[Dict[str, Any]] = None) -> Path:
        """Write provenance.json with run identity and git commit."""
        merged = dict(self._extra)
        if meta:
            merged.update(meta)
        payload = {
            "run_id": self.run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": get_git_commit(),
            "extra": merged,
        }
        return write_json(self.run_dir / "provenance.json", payload)

    def save_config(self, config: AppConfig) -> Path:
        """Persist validated AppConfig snapshot as YAML."""
        return write_yaml(self.run_dir / "config.yaml", config.to_dict())


def create_run(
    runs_base_dir: Union[str, Path],
    run_id: Optional[str] = None,
    config: Optional[AppConfig] = None,
) -> RunContext:
    """Create a new immutable run directory with environment snapshot and provenance."""
    base = Path(runs_base_dir)
    ensure_dir(base)

    if run_id is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"run_{ts}"

    run_dir = base / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ConfigError(
            f"Run directory already exists and is non-empty: {run_dir}. Cannot overwrite."
        )

    ctx = RunContext(run_dir=run_dir, run_id=run_id)
    ctx.init_layout()
    ctx.save_environment()
    ctx.save_provenance()
    if config is not None:
        ctx.save_config(config)
    return ctx
