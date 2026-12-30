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


def _load_target_series(lab_root: Path, dataset: str):
    from src.datasets.loader import chronological_train_test_split, load_air_passengers, load_retail_sales_a10

    if dataset == "a10":
        series = load_retail_sales_a10(cache_path=lab_root / "outputs" / "cache" / "a10.csv")
    elif dataset == "airpassengers":
        series = load_air_passengers(cache_path=lab_root / "outputs" / "cache" / "airline-passengers.csv")
    else:
        raise ValueError(f"Unsupported dataset: {dataset!r}")
    train, test, split_meta = chronological_train_test_split(series, train_ratio=0.8)
    return train, test, split_meta


def _display_images(paths):
    from IPython.display import Image, display

    for p in paths:
        path = Path(p)
        if path.is_file():
            display(Image(filename=str(path)))


def show_lab02_eda(lab_root: Path, artifact_dir: Path, summary, dataset: str = "a10"):
    """Display Bài 1 EDA stats and focused visuals for the selected dataset (no KPSS)."""
    from IPython.display import display

    data = summary["datasets"][dataset]
    eda = data["eda"]
    split = data["split"]
    print(f"[INFO] Dataset: {dataset} | Train 80%: {split['train_size']} thang ({split['train_start']} -> {split['train_end']})")
    display(pd.DataFrame([{
        "Dataset": dataset,
        "N (thang)": eda["n_obs"],
        "Missing": eda["missing_count"],
        "Min": eda["min"],
        "Median": eda["median"],
        "Mean": eda["mean"],
        "Std": eda["std"],
        "Max": eda["max"],
    }]))

    if dataset == "a10":
        assets = lab_root / "report" / "assets"
        plot_paths = [
            assets / "01_a10_overview.png",
            artifact_dir / "plots" / "01d_a10_decomposition_stl.png",
            artifact_dir / "plots" / "01g_a10_monthly_boxplot.png",
            artifact_dir / "plots" / "01c_a10_seasonal_heatmap.png",
        ]
    else:
        assets = lab_root / "report" / "assets"
        plot_paths = [
            assets / "01_air_overview.png",
            assets / "01d_air_decomposition_stl.png",
            assets / "01g_air_monthly_boxplot.png",
            assets / "01c_air_seasonal_heatmap.png",
        ]
    _display_images(plot_paths)


def show_lab02_features(lab_root: Path, artifact_dir: Path, summary, dataset: str = "a10"):
    """Display Bài 2 (ADF raw), Bài 3 (d=1, TH1 d=2, TH2 d=1 D=1 s=12), and Bài 4 (ACF/PACF)."""
    from IPython.display import display
    from src.models.stationarity import apply_differencing, compute_acf_pacf_values, run_adf_test

    train, _, _ = _load_target_series(lab_root, dataset)
    d1 = apply_differencing(train, d=1, D=0)
    d2 = apply_differencing(train, d=2, D=0)
    ds = apply_differencing(train, d=1, D=1, s=12)

    rows = []
    for label, s in [
        ("Chuoi goc (d=0)", train),
        ("Lan 1: Sai phan bac 1 (d=1)", d1),
        ("Lan 2 - TH1: Sai phan bac 2 (d=2)", d2),
        ("Lan 2 - TH2: Sai phan thuong + mua vu (d=1, D=1, s=12)", ds),
    ]:
        mid = len(s) // 2
        h1, h2 = s.iloc[:mid], s.iloc[mid:]
        adf = run_adf_test(s, label)
        rows.append({
            "Chuoi": label,
            "So mau": int(len(s)),
            "used_lag": int(adf["used_lag"]),
            "N (ADF)": int(adf["n_obs"]),
            "Mean (H1 -> H2)": f"{h1.mean():.4f} -> {h2.mean():.4f}",
            "Var (H1 -> H2)": f"{h1.var():.4f} -> {h2.var():.4f}",
            "Var tong": round(float(s.var()), 4),
            "ADF Stat": adf["adf_stat"],
            "Crit 5%": adf["crit_5pct"],
            "ADF p-value": f"{adf['p_value']:.4g}",
            "Ket luan": "Dung (p < 0.05)" if adf["is_stationary"] else "Chua dung (p >= 0.05)",
        })
    print(f"[INFO] Bai 2 & Bai 3 — Mean/Var & ADF ({dataset})")
    display(pd.DataFrame(rows))

    acf_d1 = compute_acf_pacf_values(d1, nlags=36)
    acf_ds = compute_acf_pacf_values(ds, nlags=36)
    print(f"[INFO] Bai 4 — ACF/PACF ({dataset})")
    display(pd.DataFrame([
        {
            "Chuoi": "Sai phan bac 1 (d=1)",
            "Nguong 95%": acf_d1["conf_bound"],
            "ACF vuot nguong": acf_d1["sig_acf_lags"][:10],
            "PACF vuot nguong": acf_d1["sig_pacf_lags"][:10],
        },
        {
            "Chuoi": "TH2: Sai phan thuong + mua vu (d=1, D=1, s=12)",
            "Nguong 95%": acf_ds["conf_bound"],
            "ACF vuot nguong": acf_ds["sig_acf_lags"][:10],
            "PACF vuot nguong": acf_ds["sig_pacf_lags"][:10],
        },
    ]))

    assets = lab_root / "report" / "assets"
    if dataset == "a10":
        plot_paths = [
            assets / "02a_a10_adf_raw_visual.png",
            assets / "02_a10_diff1_adf.png",
            assets / "02d_a10_diff2_adf.png",
            assets / "02b_a10_diff_seasonal_adf.png",
            assets / "02e_a10_adf_autolag_aic.png",
            assets / "03_a10_acf_pacf_diff1.png",
            assets / "04_a10_acf_pacf_seasonal.png",
        ]
    else:
        plot_paths = [
            assets / "02a_air_adf_raw_visual.png",
            assets / "02_air_diff1_adf.png",
            assets / "02d_air_diff2_adf.png",
            assets / "02b_air_diff_seasonal_adf.png",
            assets / "02e_air_adf_autolag_aic.png",
            assets / "03_air_acf_pacf_diff1.png",
            assets / "04_air_acf_pacf_seasonal.png",
        ]
    _display_images(plot_paths)


def show_lab02_models(lab_root: Path, artifact_dir: Path, summary, dataset: str = "a10"):
    """Display Bài 5 (5.1 -> 5.5) comparing TH1 (ARIMA d=2) vs TH2 Advanced (SARIMA d=1, D=1, s=12)."""
    from IPython.display import display
    from src.models.arima_sarima import fit_evaluate_arima, fit_evaluate_sarima

    train, test, split = _load_target_series(lab_root, dataset)
    print(f"[INFO] 5.1 Chronological Split 80/20 ({dataset})")
    display(pd.DataFrame([
        {"Phan vung": "Train", "Ty le": "80%", "So thang": split["train_size"], "Bat dau": split["train_start"], "Ket thuc": split["train_end"]},
        {"Phan vung": "Test", "Ty le": "20%", "So thang": split["test_size"], "Bat dau": split["test_start"], "Ket thuc": split["test_end"]},
    ]))

    models = [
        ("TH1 (d=2)", fit_evaluate_arima(train, test, order=(1, 2, 1))),
        ("TH1 (d=2)", fit_evaluate_arima(train, test, order=(2, 2, 1))),
        ("TH2 Nang cao (d=1, D=1, s=12)", fit_evaluate_sarima(train, test, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))),
        ("TH2 Nang cao (d=1, D=1, s=12)", fit_evaluate_sarima(train, test, order=(2, 1, 1), seasonal_order=(1, 1, 1, 12))),
    ]

    print("[INFO] 5.2 AIC / BIC & Hoi tu")
    display(pd.DataFrame([
        {"Truong hop": case, "Mo hinh": m["model_name"], "Hoi tu": m["converged"], "AIC": m["aic"], "BIC": m["bic"]}
        for case, m in models
    ]))

    print("[INFO] 5.3 Chan doan phan du (White Noise & Ljung-Box)")
    display(pd.DataFrame([
        {
            "Truong hop": case,
            "Mo hinh": m["model_name"],
            "Mean du": m["diagnostics"]["resid_mean"],
            "LB10 p": round(float(m["diagnostics"]["lb_lag_10_pval"]), 4),
            "LB20 p": f"{m['diagnostics']['lb_lag_20_pval']:.4g}",
            "White Noise": m["diagnostics"]["is_white_noise"],
        }
        for case, m in models
    ]))

    print("[INFO] 5.5 Danh gia MAE, RMSE, MAPE tren Test")
    display(pd.DataFrame([
        {
            "Truong hop": case,
            "Mo hinh": m["model_name"],
            "MAE": m["MAE"],
            "RMSE": m["RMSE"],
            "MAPE (%)": m["MAPE"],
            "Max Abs Error": m["max_abs_error"],
            "Max Error Date": m["max_error_date"],
        }
        for case, m in models
    ]))

    assets = lab_root / "report" / "assets"
    if dataset == "a10":
        plot_paths = [
            assets / "05_a10_split_bar.png",
            assets / "05a_a10_aic_bic_compare.png",
            assets / "05d_a10_model_selection_curve.png",
            assets / "05c_a10_arima_d2_residuals.png",
            assets / "05b_a10_sarima_residuals.png",
            assets / "06c_a10_th1_vs_th2_forecast.png",
            assets / "06d_a10_th1_vs_th2_metrics.png",
        ]
    else:
        plot_paths = [
            assets / "05_air_split_bar.png",
            assets / "05a_air_aic_bic_compare.png",
            assets / "05d_air_model_selection_curve.png",
            assets / "05c_air_arima_d2_residuals.png",
            assets / "05b_air_sarima_residuals.png",
            assets / "06c_air_th1_vs_th2_forecast.png",
            assets / "06d_air_th1_vs_th2_metrics.png",
        ]
    _display_images(plot_paths)
