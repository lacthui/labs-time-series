"""Contracts for chronological model validation."""

import pandas as pd
import pytest

from src.evaluation.validation import expanding_folds, seasonal_naive, validate_candidates
from src.models.arima_sarima import compute_forecast_metrics


def series():
    return pd.Series(range(1, 121), index=pd.date_range("2000-01-01", periods=120, freq="MS"), dtype=float)


def test_expanding_folds_are_chronological_and_disjoint():
    data = series()
    folds = list(expanding_folds(data, horizon=12, n_folds=3))
    assert [len(train) for train, _ in folds] == [84, 96, 108]
    assert all(len(valid) == 12 and train.index[-1] < valid.index[0] for train, valid in folds)
    assert folds[0][1].index[-1] < folds[1][1].index[0]
    with pytest.raises(ValueError):
        list(expanding_folds(data.iloc[:40], horizon=12, n_folds=3, min_train=24))


def test_seasonal_naive_repeats_last_season():
    data = series()
    index = pd.date_range("2010-01-01", periods=24, freq="MS")
    forecast = seasonal_naive(data, index, period=12)
    assert forecast.index.equals(index)
    assert forecast.tolist() == data.iloc[-12:].tolist() * 2


def test_selection_uses_only_complete_converged_folds():
    data = series()
    seen = []

    def evaluator(name, train, valid):
        seen.append((name, train.index[-1], valid.index[0], valid.index[-1]))
        return {"RMSE": 1.0 if name == "bad" else 2.0, "MAE": 1.0, "MAPE": 1.0,
                "converged": name != "bad"}

    result = validate_candidates(data, ["bad", "good"], evaluator, horizon=12, n_folds=3)
    assert result["selected"] == "good"
    assert len(seen) == 6
    assert all(train_end < valid_start <= valid_end for _, train_end, valid_start, valid_end in seen)
    assert next(row for row in result["ranking"] if row["name"] == "bad")["eligible"] is False


def test_metrics_reject_misaligned_and_zero_targets():
    data = series().iloc[:12]
    shifted = data.copy()
    shifted.index = shifted.index + pd.DateOffset(months=1)
    with pytest.raises(ValueError, match="index"):
        compute_forecast_metrics(data, shifted)
    data.iloc[0] = 0
    with pytest.raises(ValueError, match="zero"):
        compute_forecast_metrics(data, data)
