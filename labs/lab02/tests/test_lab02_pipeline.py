"""Unit tests for Lab 2 (loader, anti-leakage split, ADF, differencing, ARIMA, SARIMA)."""

import numpy as np
import pandas as pd

from src.datasets.loader import chronological_train_test_split, inspect_series_summary
from src.models.arima_sarima import fit_evaluate_arima, fit_evaluate_sarima
from src.models.stationarity import (
    apply_differencing,
    compute_acf_pacf_values,
    run_adf_test,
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
