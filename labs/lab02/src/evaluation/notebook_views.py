"""Shared notebook views for the selected Lab 2 artifact or a fresh run."""

import json
from pathlib import Path

import pandas as pd

from src.models.stationarity import format_kpss_pvalue


def resolve_plot(lab_root: Path, artifact_dir: Path, run_id: str, filename: str) -> Path:
    """Resolve a run plot, with explicit fallbacks for the published v15 figures."""
    plot = artifact_dir / "plots" / filename
    if plot.is_file():
        return plot
    legacy = {
        "airpassengers_raw_train.png": "airpassengers_raw_train.png",
        "airpassengers_acf_pacf_diff12.png": "airpassengers_acf_pacf_diff12.png",
        "airpassengers_stl_vs_classical.png": "airpassengers_stl_vs_classical.png",
    }
    if run_id == "lab02_v15" and filename in legacy:
        asset = lab_root / "notebooks" / "assets" / legacy[filename]
        if asset.is_file():
            return asset
    raise FileNotFoundError(f"Plot {filename!r} is missing for run {run_id!r}.")


def transformation_table(data):
    """Format KPSS bounds for display without changing stored test values."""
    table = pd.DataFrame(data["transformations"])
    table["kpss_pvalue"] = table["kpss_pvalue"].map(format_kpss_pvalue)
    return table


def load_notebook_artifacts(lab_root: Path, mode: str = "view"):
    if mode == "train":
        from src.evaluation.pipeline import run_lab02_pipeline

        result = run_lab02_pipeline(lab_root)
        return Path(result["run_dir"]), result["summary"]
    if mode != "view":
        raise ValueError("mode must be 'view' or 'train'.")
    artifact_dir = lab_root / "outputs" / "published" / "lab02"
    summary = json.loads((artifact_dir / "metrics" / "summary.json").read_text(encoding="utf-8"))
    return artifact_dir, summary


def show_plots(artifact_dir: Path, filenames):
    from IPython.display import Image, display

    for filename in filenames:
        display(Image(filename=str(artifact_dir / "plots" / filename)))


def show_eda(artifact_dir: Path, summary):
    from IPython.display import display

    for key, data in summary["datasets"].items():
        print(key, "Train")
        display(pd.DataFrame([data["eda"]]))
        display(pd.DataFrame(data["monthly"]))
        display(pd.DataFrame(data["outliers"]["monthly_context"]))
        display(pd.DataFrame({
            name: data["decomposition"][name]
            for name in ("stl", "classical_multiplicative", "classical_additive")
        }).T)
        show_plots(artifact_dir, [f"eda_{key}_train.png"])
        if key == "airpassengers":
            from IPython.display import Image

            plot = resolve_plot(artifact_dir.parents[2], artifact_dir, summary["run_id"],
                                "airpassengers_stl_vs_classical.png")
            display(Image(filename=str(plot)))


def show_features(artifact_dir: Path, summary, include_seasonal_plot: bool = True):
    from IPython.display import display
    from src.models.exploration import explain_differencing

    for key, data in summary["datasets"].items():
        print(key, "Transformations")
        display(transformation_table(data)[["name", "count", "std", "adf_stat", "p_value", "kpss_stat", "kpss_pvalue"]])
        display(pd.DataFrame([{"series": name, **row} for name, row in data["acf_pacf"].items()]))
        for decision in data["decisions"]:
            print(decision)
        print(explain_differencing(data))
        show_plots(artifact_dir, [f"features_{key}_train.png"])
        acf_plots = {
            "a10": ["03_a10_acf_pacf_diff1.png", "04_a10_acf_pacf_seasonal.png"],
            "airpassengers": ["airpassengers_acf_pacf_seasonal.png"],
        }
        print("ACF/PACF", key)
        show_plots(artifact_dir, acf_plots[key])
        if key == "airpassengers" and include_seasonal_plot:
            from IPython.display import Image, display

            plot = resolve_plot(artifact_dir.parents[2], artifact_dir, summary["run_id"],
                                "airpassengers_acf_pacf_diff12.png")
            display(Image(filename=str(plot)))


def show_models(artifact_dir: Path, summary):
    from IPython.display import display

    display(pd.DataFrame(summary["models"])[[
        "dataset", "model_name", "converged", "aic", "bic", "MAE", "RMSE", "MAPE",
        "lb_lag_10_pval", "lb_lag_20_pval", "is_white_noise",
    ]])
    for key, data in summary["datasets"].items():
        validation = data.get("validation")
        if not validation:
            continue
        print(key, "Validation", validation["selected"])
        display(pd.DataFrame(validation["ranking"]))
        display(pd.DataFrame(validation["folds"]))
        display(pd.DataFrame([validation["selected_holdout"], validation["seasonal_naive_holdout"]]))
        show_plots(artifact_dir, [f"validation_{key}.png", f"residuals_{key}_selected.png"])
    show_plots(artifact_dir, [
        "05_a10_arima_residuals.png", "05b_a10_sarima_residuals.png", "06_a10_forecasts_compare.png",
        "06b_a10_model_metrics_compare.png", "airpassengers_forecasts_compare.png",
    ])
