"""Unit tests for Lab 2 (loader, split, ADF/KPSS, log, IQR, decomposition, ACF, models, pipeline)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.datasets.loader import (
    chronological_train_test_split,
    detect_iqr_outliers,
    inspect_series_summary,
    load_air_passengers,
)
from src.evaluation.pipeline import run_lab02_pipeline
from src.models.arima_sarima import fit_evaluate_arima, fit_evaluate_sarima
from src.models.arima_sarima import diagnose_residuals
from src.models.decomposition import compare_stl_vs_classical
from src.models.exploration import analyze_training_series
from src.models.stationarity import (
    apply_differencing,
    apply_log_transform,
    compute_acf_pacf_values,
    run_adf_test,
    run_kpss_test,
)


def _make_synthetic_seasonal_series(n: int = 120) -> pd.Series:
    idx = pd.date_range("2000-01-01", periods=n, freq="MS")
    t = np.arange(n, dtype=np.float64)
    vals = 10.0 + 0.15 * t + 3.0 * np.sin(2.0 * np.pi * t / 12.0) + np.random.default_rng(42).normal(0, 0.3, n)
    return pd.Series(vals, index=idx, name="retail_sales")


def test_chronological_split_anti_leakage() -> None:
    s = _make_synthetic_seasonal_series(100)
    train, test, meta = chronological_train_test_split(s, train_ratio=0.8)
    assert len(train) == 80
    assert len(test) == 20
    assert train.index.max() < test.index.min()
    assert meta["train_size"] == 80
    summary = inspect_series_summary(s)
    assert summary["n_obs"] == 100
    assert summary["missing_count"] == 0


def test_adf_and_differencing_stationarity() -> None:
    s = _make_synthetic_seasonal_series(120)
    adf_raw = run_adf_test(s, name="raw")
    assert adf_raw["is_stationary"] is False

    diff_seas = apply_differencing(s, d=1, D=1, s=12)
    adf_diff = run_adf_test(diff_seas, name="diff_seas")
    assert adf_diff["is_stationary"] is True
    assert adf_diff["p_value"] < 0.05

    ap = compute_acf_pacf_values(diff_seas, nlags=24)
    assert ap["nlags"] == 24
    assert ap["conf_bound"] > 0
    assert len(ap["bartlett_lower"]) == len(ap["acf"])
    assert len(ap["bartlett_upper"]) == len(ap["acf"])
    assert "sig_acf_bartlett_lags" in ap
    assert np.allclose(ap["bartlett_lower"], -ap["bartlett_upper"])
    assert ap["sig_acf_bartlett_lags"] == [
        i for i in range(1, len(ap["acf"])) if abs(ap["acf"][i]) > ap["bartlett_upper"][i]
    ]
    wider = compute_acf_pacf_values(diff_seas, nlags=24, alpha=0.01)
    assert wider["conf_bound"] > ap["conf_bound"]


def test_training_analysis_contains_only_training_observations() -> None:
    series = _make_synthetic_seasonal_series(120)
    train, _, _ = chronological_train_test_split(series)
    analysis = analyze_training_series(train)
    assert analysis["summary"]["eda"]["n_obs"] == len(train)
    assert sum(row["count"] for row in analysis["summary"]["monthly"]) == len(train)
    assert len(analysis["summary"]["transformations"]) == 8
    assert all(values.index.max() <= train.index.max() for values in analysis["series"].values())


def test_kpss_log_transform_and_iqr_outliers() -> None:
    s = _make_synthetic_seasonal_series(120)
    kpss_raw = run_kpss_test(s, name="raw")
    assert kpss_raw["kpss_is_stationary"] is False
    kpss_diff = run_kpss_test(apply_differencing(s, d=1, D=1, s=12), name="diff_seas")
    assert kpss_diff["kpss_is_stationary"] is True

    logged = apply_log_transform(s)
    assert np.allclose(logged.to_numpy(), np.log(s.to_numpy()))
    with pytest.raises(ValueError):
        apply_log_transform(pd.Series([1.0, 0.0, -1.0]))

    clean = pd.Series(np.arange(1.0, 21.0), index=pd.date_range("2000-01-01", periods=20, freq="MS"))
    clean.iloc[5] = 100.0
    info = detect_iqr_outliers(clean, multiplier=1.5)
    assert info["count"] == 1
    assert info["dates"] == ["2000-06-01"]
    assert info["values"] == [100.0]


def test_stl_vs_classical_decomposition() -> None:
    s = _make_synthetic_seasonal_series(120)
    comp = compare_stl_vs_classical(s, period=12)
    assert set(comp.keys()) >= {"stl", "classical_multiplicative", "classical_additive", "series"}
    assert comp["stl"]["resid_std"] > 0
    assert comp["classical_multiplicative"]["resid_std"] > 0
    assert "resid_acf12" in comp["stl"]


def test_pipeline_end_to_end_with_config_split_ratio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab_root = tmp_path / "lab02"
    (lab_root / "config").mkdir(parents=True)
    cfg_src = Path(__file__).resolve().parent.parent / "config" / "default_config.yaml"
    shutil.copy2(cfg_src, lab_root / "config" / "default_config.yaml")

    monkeypatch.setattr(
        "src.evaluation.pipeline.load_retail_sales_a10",
        lambda cache_path=None, url=None: _make_synthetic_seasonal_series(120),
    )
    monkeypatch.setattr(
        "src.evaluation.pipeline.load_air_passengers",
        lambda cache_path=None, url=None: _make_synthetic_seasonal_series(120),
    )

    result = run_lab02_pipeline(lab_root, run_id="test_run")
    summary = result["summary"]
    assert summary["split"]["train_size"] == 96
    assert summary["split"]["test_size"] == 24
    assert summary["split"]["train_ratio_config"] == 0.8
    assert "outliers_iqr_train" in summary
    assert "decomposition_comparison" in summary
    assert "sig_acf_bartlett_lags" in summary["acf_pacf_diff1_summary"]
    assert len(summary["models"]) == 8
    assert len(summary["datasets"]["airpassengers"]["models"]) == 4
    for key in ("a10", "airpassengers"):
        validation = summary["datasets"][key]["validation"]
        assert validation["selected"] is not None
        assert validation["n_folds"] == 3
        assert all(fold["train_end"] < fold["valid_start"] for fold in validation["folds"])
        assert all(fold["valid_end"] <= summary["datasets"][key]["split"]["train_end"]
                   for fold in validation["folds"])
    assert summary["datasets"]["a10"]["eda"]["n_obs"] == 96
    assert summary["datasets"]["airpassengers"]["eda"]["n_obs"] == 96
    assert len(summary["datasets"]["airpassengers"]["transformations"]) == 8
    assert set(summary["datasets"]["airpassengers"]["acf_pacf"]) == {"diff1", "diff1_diff12"}

    run_dir = Path(result["run_dir"])
    assert (run_dir / "metrics" / "summary.json").exists()
    assert (run_dir / "plots" / "01f_a10_stl_vs_classical.png").exists()
    assert (run_dir / "plots" / "01g_a10_monthly_boxplot.png").exists()
    assert (run_dir / "plots" / "features_airpassengers_train.png").exists()
    assert (run_dir / "plots" / "airpassengers_acf_pacf_diff12.png").exists()
    assert (run_dir / "plots" / "airpassengers_stl_vs_classical.png").exists()
    assert (run_dir / "plots" / "residuals_airpassengers_selected.png").exists()
    assert (run_dir / "plots" / "validation_a10.png").exists()
    saved = json.loads((run_dir / "metrics" / "summary.json").read_text(encoding="utf-8"))
    assert saved["run_id"] == "test_run"


def test_arima_and_sarima_evaluation() -> None:
    s = _make_synthetic_seasonal_series(120)
    train, test, _ = chronological_train_test_split(s, train_ratio=0.8)

    res_arima = fit_evaluate_arima(train, test, order=(1, 1, 1))
    assert res_arima["converged"] is True
    assert len(res_arima["forecast"]) == 24
    assert res_arima["RMSE"] > 0

    res_sarima = fit_evaluate_sarima(train, test, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))
    assert res_sarima["converged"] is True
    assert len(res_sarima["forecast"]) == 24
    assert res_sarima["RMSE"] < res_arima["RMSE"]
    assert res_sarima["diagnostics"]["burn_in"] == 13
    assert res_sarima["diagnostics"]["model_df"] == 4


def test_residual_diagnostics_apply_burn_in_and_require_both_ljung_box_lags() -> None:
    rng = np.random.default_rng(7)
    residuals = pd.Series(rng.normal(size=200))
    residuals.iloc[0] = 100.0
    diagnostics = diagnose_residuals(residuals, burn_in=13, model_df=4)

    assert diagnostics["burn_in"] == 13
    assert diagnostics["resid_count"] == 187
    assert "lb_lag_10_pval" in diagnostics
    assert "lb_lag_20_pval" in diagnostics
    assert diagnostics["is_white_noise"] is True

    seasonal = pd.Series(np.tile([1.0, -1.0], 100))
    seasonal_diagnostics = diagnose_residuals(seasonal, model_df=4)
    assert seasonal_diagnostics["is_white_noise"] is False


def test_airpassengers_loader_validates_months_and_values(tmp_path: Path) -> None:
    cache = tmp_path / "airline-passengers.csv"
    cache.write_text('Month,Passengers\n1949-01,112\n1949-02,118\n1949-03,132\n', encoding="utf-8")
    series = load_air_passengers(cache_path=cache)
    assert series.index.is_monotonic_increasing
    assert series.tolist() == [112.0, 118.0, 132.0]

    cache.write_text('Month,Passengers\n1949-01,112\n1949-01,118\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_air_passengers(cache_path=cache)

    cache.write_text('Month,Passengers\n1949-01,112\n1949-03,132\n', encoding="utf-8")
    with pytest.raises(ValueError, match="consecutive"):
        load_air_passengers(cache_path=cache)
