# -*- coding: utf-8 -*-
"""Reproduce Lab 2 artifacts from code (a10.csv pipeline) and save a real run."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.pipeline import run_lab02_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Lab 2 pipeline on a10.csv.")
    parser.add_argument(
        "--run-id",
        type=str,
        default="",
        help="Run ID used under outputs/runs/ (default: timestamp run_YYYYMMDD_HHMMSS).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_lab02_pipeline(PROJECT_ROOT, run_id=args.run_id)
    summary = result["summary"]
    print(f"[INFO] Run saved at: {result['run_dir']}")
    print(f"[INFO] run_id: {summary['run_id']}")
    print(f"[INFO] split: {summary['split']['train_size']} train / {summary['split']['test_size']} test")
    print(f"[INFO] IQR outliers on Train: {summary['outliers_iqr_train']['count']} ({summary['outliers_iqr_train']['treatment']})")
    print("[INFO] Model metrics:")
    for row in summary["models"]:
        print(
            f"  {row['dataset']} {row['model_name']}: AIC={row['aic']} BIC={row['bic']} "
            f"MAE={row['MAE']} RMSE={row['RMSE']} MAPE={row['MAPE']}%"
        )
    print(json.dumps({"run_dir": result["run_dir"], "run_id": summary["run_id"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
