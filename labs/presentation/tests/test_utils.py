"""Unit tests for L0 seed, atomic I/O, checksums, provenance, and logging."""

import json
import logging
from pathlib import Path

import pytest

from src.utils.config import AppConfig
from src.utils.errors import ArtifactMissingError, ConfigError, LeakageError, ShapeError
from src.utils.io import atomic_write, read_json, relpath_str, sha256_file, sha256_text, write_json
from src.utils.logging_utils import get_logger
from src.utils.provenance import create_run
from src.utils.seed import set_global_seed


def test_set_global_seed_is_reproducible() -> None:
    import random

    set_global_seed(123, deterministic=False)
    seq1 = [random.random() for _ in range(5)]
    set_global_seed(123, deterministic=False)
    seq2 = [random.random() for _ in range(5)]
    assert seq1 == seq2

    with pytest.raises(ValueError):
        set_global_seed(-5)


def test_atomic_io_and_sha256(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "sample.json"
    write_json(target, {"status": "ok", "count": 3})
    assert target.exists()
    assert read_json(target) == {"status": "ok", "count": 3}

    digest_file = sha256_file(target)
    digest_text = sha256_text(target.read_text(encoding="utf-8"))
    assert digest_file == digest_text

    with pytest.raises(ArtifactMissingError):
        read_json(tmp_path / "missing.json")


def test_relpath_str_avoids_leaking_root(tmp_path: Path) -> None:
    sub = tmp_path / "outputs" / "published" / "fig.png"
    sub.parent.mkdir(parents=True)
    sub.write_bytes(b"png")
    assert relpath_str(sub, root=tmp_path) == "outputs/published/fig.png"


def test_create_run_is_immutable(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    cfg = AppConfig()
    ctx = create_run(runs_dir, run_id="run_test_01", config=cfg)

    assert (ctx.run_dir / "environment_snapshot.json").exists()
    assert (ctx.run_dir / "provenance.json").exists()
    assert (ctx.run_dir / "config.yaml").exists()

    ctx.record("note", "verified")
    prov = json.loads((ctx.run_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["extra"]["note"] == "verified"

    with pytest.raises(ConfigError):
        create_run(runs_dir, run_id="run_test_01")


def test_exception_hierarchy_and_logger(tmp_path: Path) -> None:
    err = ShapeError((32, 5, 4), (32, 4, 1))
    assert "Shape mismatch" in str(err)
    assert issubclass(LeakageError, Exception)

    log_path = tmp_path / "logs" / "app.log"
    logger = get_logger("test_skel_logger", log_file=log_path, level=logging.INFO, json_format=True)
    logger.info("hello", extra={"requestId": "req-1", "entryPoint": "cli"})
    content = log_path.read_text(encoding="utf-8").strip()
    parsed = json.loads(content)
    assert parsed["requestId"] == "req-1"
    assert parsed["entryPoint"] == "cli"
