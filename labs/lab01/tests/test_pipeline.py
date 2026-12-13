"""Integration test for Lab 1 end-to-end pipeline."""

from pathlib import Path
import shutil

from src.evaluation.pipeline import run_lab01_pipeline


def test_run_lab01_pipeline_generates_summary_and_figures(tmp_path: Path) -> None:
    lab_root = Path(__file__).resolve().parent.parent
    work_dir = tmp_path / "lab01_work"
    shutil.copytree(lab_root / "config", work_dir / "config")

    run_dir, summary = run_lab01_pipeline(config_path="config/default_config.yaml", base_dir=work_dir)
    assert (run_dir / "metrics" / "summary.json").exists()
    assert summary["dataset"]["n_obs"] == 144
    assert summary["data_quality"]["missing_after_ffill"] == 0
    assert summary["data_quality"]["missing_after_interpolate"] == 0

    figures_dir = run_dir / "plots"
    for fname in summary["figures"].values():
        assert (figures_dir / fname).exists(), f"Missing generated figure: {fname}"
