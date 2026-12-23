"""End-to-end execution pipeline for Lab 2 (ADF, Differencing, ACF/PACF, ARIMA & SARIMA on a10.csv)."""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from src.datasets.loader import (
    chronological_train_test_split,
    detect_iqr_outliers,
    inspect_series_summary,
    load_retail_sales_a10,
)
from src.evaluation.plots import (
    plot_acf_pacf_stationary,
    plot_differencing_and_adf,
    plot_distribution_and_boxplot,
    plot_lag_scatter,
    plot_log_variance_stabilization,
    plot_model_metrics_comparison,
    plot_monthly_calendar_boxplot,
    plot_overview_eda,
    plot_residual_diagnostics,
    plot_seasonal_and_heatmap,
    plot_seasonal_diff_comparison,
    plot_stl_decomposition,
    plot_stl_vs_classical,
    plot_train_test_forecasts,
)
from src.models.arima_sarima import fit_evaluate_arima, fit_evaluate_sarima
from src.models.decomposition import compare_stl_vs_classical
from src.models.stationarity import (
    apply_differencing,
    apply_log_transform,
    compute_acf_pacf_values,
    run_adf_test,
    run_kpss_test,
)
from src.utils.config import load_config
from src.utils.io import write_json
from src.utils.provenance import create_run
from src.utils.seed import set_global_seed


def run_lab02_pipeline(lab_root: Path, run_id: str = "") -> Dict[str, Any]:
    """Execute full Lab 2 pipeline on Monthly Retail Sales (a10.csv) and save immutable artifacts."""
    set_global_seed(42)
    actual_run_id = run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    cfg = load_config(lab_root / "config" / "default_config.yaml")
    ctx = create_run(lab_root / "outputs" / "runs", run_id=actual_run_id, config=cfg)
    run_dir = ctx.run_dir
    plots_dir = ctx.plots_dir
    metrics_dir = ctx.metrics_dir

    # 1. Load data & Chronological split ratio from config (80/20 for Lab 2 brief)
    cache_csv = lab_root / "outputs" / "cache" / "a10.csv"
    series = load_retail_sales_a10(cache_path=cache_csv)
    eda_summary = inspect_series_summary(series)
    train_ratio = float(cfg.data.train_ratio)
    test_ratio = float(cfg.data.test_ratio)
    seasonal_period = int(cfg.domain_params.get("seasonal_period", 12))
    iqr_multiplier = float(cfg.domain_params.get("iqr_multiplier", 1.5))
    train, test, split_meta = chronological_train_test_split(series, train_ratio=train_ratio)
    split_meta = {
        **split_meta,
        "train_ratio_config": train_ratio,
        "val_ratio_config": float(cfg.data.val_ratio),
        "test_ratio_config": test_ratio,
    }

    # 1b. IQR outlier check on Train (docs/time_series.md Step 2)
    outlier_info = detect_iqr_outliers(train, multiplier=iqr_multiplier)
    if outlier_info["count"] == 0:
        outlier_info["treatment"] = "none"
        outlier_info["reason"] = "No IQR outliers detected on Train."
    else:
        outlier_info["treatment"] = "kept_raw"
        outlier_info["reason"] = (
            "Outlier point(s) on Train are legitimate seasonal peak(s) at the end of the series; "
            "capping/ffill would bias the latest level used by ARIMA/SARIMA, so no rows are dropped or modified."
        )

    # 1c. STL vs Classical decomposition comparison on Train (docs/time_series.md Step 3)
    decomposition_comparison = compare_stl_vs_classical(train, period=seasonal_period)

    # 2. ADF & KPSS on raw train series + Differencing d=1 + Log transform
    adf_raw = {**run_adf_test(train, name="train_raw"), **run_kpss_test(train, name="train_raw")}
    train_diff1 = apply_differencing(train, d=1, D=0)
    adf_diff1 = {**run_adf_test(train_diff1, name="train_diff1"), **run_kpss_test(train_diff1, name="train_diff1")}

    log_train = apply_log_transform(train)
    log_diff1 = apply_differencing(log_train, d=1, D=0)
    adf_log_diff1 = {**run_adf_test(log_diff1, name="log_diff1"), **run_kpss_test(log_diff1, name="log_diff1")}

    # 3. Seasonal + regular differencing (d=1, D=1, s=12) for SARIMA insight
    train_diff_seasonal = apply_differencing(train, d=1, D=1, s=seasonal_period)
    adf_diff_seasonal = {
        **run_adf_test(train_diff_seasonal, name="train_diff1_seasonal12"),
        **run_kpss_test(train_diff_seasonal, name="train_diff1_seasonal12"),
    }

    # 4. ACF & PACF on stationary differenced train series (flat + Bartlett bands)
    acf_pacf_diff1 = compute_acf_pacf_values(train_diff1, nlags=36)
    acf_pacf_seas = compute_acf_pacf_values(train_diff_seasonal, nlags=36)

    # 5. Fit & Evaluate ARIMA(1,1,1), ARIMA(2,1,1), and SARIMA(1,1,1)x(1,1,1,12)
    res_arima_111 = fit_evaluate_arima(train, test, order=(1, 1, 1))
    res_arima_211 = fit_evaluate_arima(train, test, order=(2, 1, 1))
    res_sarima = fit_evaluate_sarima(train, test, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))
    all_models = [res_arima_111, res_arima_211, res_sarima]

    # Pick best ARIMA (lowest AIC among ARIMA candidates) for residual plot + best overall
    best_arima = min([res_arima_111, res_arima_211], key=lambda x: x["aic"])

    # 6. Generate 14 clean Vietnamese plots (5 EDA + 5 Feature Eng + 4 Modeling)
    plot_overview_eda(series, plots_dir / "01_a10_overview.png")
    plot_distribution_and_boxplot(train, plots_dir / "01b_a10_distribution_boxplot.png")
    plot_seasonal_and_heatmap(train, plots_dir / "01c_a10_seasonal_heatmap.png")
    plot_stl_decomposition(train, plots_dir / "01d_a10_decomposition_stl.png")
    plot_lag_scatter(train, plots_dir / "01e_a10_lag_scatter.png")
    plot_stl_vs_classical(decomposition_comparison, plots_dir / "01f_a10_stl_vs_classical.png")
    plot_monthly_calendar_boxplot(train, plots_dir / "01g_a10_monthly_boxplot.png")
    plot_differencing_and_adf(train, train_diff1, adf_raw, adf_diff1, plots_dir / "02_a10_diff1_adf.png")
    plot_seasonal_diff_comparison(
        train_diff1, train_diff_seasonal, adf_diff1, adf_diff_seasonal, plots_dir / "02b_a10_diff_seasonal_adf.png"
    )
    plot_log_variance_stabilization(
        train, log_train, log_diff1, adf_log_diff1, plots_dir / "02c_a10_log_stabilization.png"
    )
    plot_acf_pacf_stationary(acf_pacf_diff1, "Bài 4 (Sai phân d=1)", plots_dir / "03_a10_acf_pacf_diff1.png")
    plot_acf_pacf_stationary(acf_pacf_seas, "Mùa vụ (d=1, D=1, s=12)", plots_dir / "04_a10_acf_pacf_seasonal.png")
    plot_residual_diagnostics(best_arima, plots_dir / "05_a10_arima_residuals.png")
    plot_residual_diagnostics(res_sarima, plots_dir / "05b_a10_sarima_residuals.png")
    plot_train_test_forecasts(train, test, all_models, plots_dir / "06_a10_forecasts_compare.png")

    # 7. Save structured metrics summary & provenance
    model_rows = [
        {
            "model_name": m["model_name"],
            "aic": m["aic"],
            "bic": m["bic"],
            "converged": m["converged"],
            "MAE": m["MAE"],
            "RMSE": m["RMSE"],
            "MAPE": m["MAPE"],
            "max_abs_error": m["max_abs_error"],
            "max_error_date": m["max_error_date"],
            "resid_mean": m["diagnostics"]["resid_mean"],
            "resid_std": m["diagnostics"]["resid_std"],
            "lb_lag_10_pval": m["diagnostics"].get("lb_lag_10_pval"),
            "lb_lag_20_pval": m["diagnostics"].get("lb_lag_20_pval"),
            "is_white_noise_lb10": m["diagnostics"]["is_white_noise_lb10"],
        }
        for m in all_models
    ]
    plot_model_metrics_comparison(model_rows, plots_dir / "06b_a10_model_metrics_compare.png")

    decomposition_summary = {
        key: value
        for key, value in decomposition_comparison.items()
        if key != "series"
    }

    summary = {
        "run_id": actual_run_id,
        "dataset": "Monthly Retail Sales (a10.csv)",
        "split_policy": {
            "ratio": f"{int(round(train_ratio * 100))}/{int(round(test_ratio * 100))}",
            "waiver": "Lab 2 brief requires 80/20; docs/time_series.md default 70/15/15 is waived in DEFINE.md.",
        },
        "eda": eda_summary,
        "split": split_meta,
        "outliers_iqr_train": outlier_info,
        "decomposition_comparison": decomposition_summary,
        "adf_raw": adf_raw,
        "adf_diff1": adf_diff1,
        "adf_log_diff1": adf_log_diff1,
        "adf_diff1_seasonal12": adf_diff_seasonal,
        "acf_pacf_diff1_summary": {
            "conf_bound": acf_pacf_diff1["conf_bound"],
            "sig_acf_lags": acf_pacf_diff1["sig_acf_lags"][:12],
            "sig_acf_bartlett_lags": acf_pacf_diff1["sig_acf_bartlett_lags"][:12],
            "sig_pacf_lags": acf_pacf_diff1["sig_pacf_lags"][:12],
            "bartlett_ci_lag12": [
                round(float(acf_pacf_diff1["bartlett_lower"][12]), 4),
                round(float(acf_pacf_diff1["bartlett_upper"][12]), 4),
            ],
        },
        "acf_pacf_seasonal_summary": {
            "conf_bound": acf_pacf_seas["conf_bound"],
            "sig_acf_lags": acf_pacf_seas["sig_acf_lags"][:12],
            "sig_acf_bartlett_lags": acf_pacf_seas["sig_acf_bartlett_lags"][:12],
            "sig_pacf_lags": acf_pacf_seas["sig_pacf_lags"][:12],
        },
        "models": model_rows,
    }
    write_json(metrics_dir / "summary.json", summary)

    return {"run_dir": str(run_dir), "summary": summary}
