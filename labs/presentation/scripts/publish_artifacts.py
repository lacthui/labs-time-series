# -*- coding: utf-8 -*-
"""Publish selected experimental evidence from outputs/runs/<run_id>/ to outputs/published/.

Reads explicit run IDs from config/publication.json (never auto-selects newest run),
filters out heavy checkpoints and private raw logs, computes SHA256 checksums,
and writes outputs/published/manifest.json.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io import ensure_dir, read_json, relpath_str, sha256_file, write_json
from src.utils.logging_utils import get_logger

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".svg", ".csv", ".json", ".md"}
BLOCKED_EXTENSIONS = {".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".bin", ".pkl", ".sqlite", ".db", ".log"}
ALLOWED_SUBDIRS = ("plots", "eda", "metrics", "predictions", "preprocessing")

logger = get_logger("publish_artifacts")


def publish_selected_runs(
    publication_config_path: Path,
    runs_dir: Path,
    published_dir: Path,
) -> Dict:
    """Copy whitelisted evidence files from explicitly selected runs into outputs/published/."""
    pub_cfg = read_json(publication_config_path)
    selected: Dict[str, str] = pub_cfg.get("selected_runs") or {}
    if not selected:
        raise ValueError(
            "config/publication.json has empty 'selected_runs'. "
            "Declare explicit run IDs before publishing; never auto-pick newest run."
        )

    ensure_dir(published_dir)
    published_files: List[Dict[str, str]] = []

    for alias, run_id in selected.items():
        run_root = runs_dir / run_id
        if not run_root.exists():
            raise FileNotFoundError(f"Selected run directory not found for {alias!r}: {run_root}")

        for top_file in ("config.yaml", "environment_snapshot.json", "provenance.json"):
            src_file = run_root / top_file
            if src_file.exists():
                dst_file = published_dir / alias / top_file
                ensure_dir(dst_file.parent)
                shutil.copy2(src_file, dst_file)
                published_files.append(
                    {
                        "alias": alias,
                        "run_id": run_id,
                        "path": relpath_str(dst_file, root=PROJECT_ROOT),
                        "sha256": sha256_file(dst_file),
                    }
                )

        for subdir in ALLOWED_SUBDIRS:
            src_sub = run_root / subdir
            if not src_sub.exists():
                continue
            for item in sorted(src_sub.rglob("*")):
                if not item.is_file():
                    continue
                suffix = item.suffix.lower()
                if suffix in BLOCKED_EXTENSIONS or suffix not in ALLOWED_EXTENSIONS:
                    continue
                rel_inside = item.relative_to(run_root)
                dst_file = published_dir / alias / rel_inside
                ensure_dir(dst_file.parent)
                shutil.copy2(item, dst_file)
                published_files.append(
                    {
                        "alias": alias,
                        "run_id": run_id,
                        "path": relpath_str(dst_file, root=PROJECT_ROOT),
                        "sha256": sha256_file(dst_file),
                    }
                )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_policy": pub_cfg.get("selection_policy", "explicit_run_ids_only"),
        "selected_runs": selected,
        "file_count": len(published_files),
        "files": published_files,
    }
    write_json(published_dir / "manifest.json", manifest)
    logger.info("Published %d evidence files from %d selected runs.", len(published_files), len(selected))
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish explicitly selected run evidence.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "publication.json")
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "outputs" / "runs")
    parser.add_argument("--published-dir", type=Path, default=PROJECT_ROOT / "outputs" / "published")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    publish_selected_runs(args.config, args.runs_dir, args.published_dir)


if __name__ == "__main__":
    main()
