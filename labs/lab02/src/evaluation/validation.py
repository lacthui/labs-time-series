"""Expanding-window validation using only the outer training series."""

from typing import Callable

import numpy as np
import pandas as pd

from src.models.arima_sarima import compute_forecast_metrics, fit_evaluate_arima, fit_evaluate_sarima


def expanding_folds(series, horizon=12, n_folds=3, min_train=48):
    if horizon < 1 or n_folds < 1 or len(series) - horizon * n_folds < min_train:
        raise ValueError("Insufficient training history for the requested folds.")
    if not series.index.is_monotonic_increasing or not series.index.is_unique:
        raise ValueError("Series index must be strictly increasing.")
    first = len(series) - horizon * n_folds
    for end in range(first, len(series), horizon):
        yield series.iloc[:end].copy(), series.iloc[end:end + horizon].copy()


def seasonal_naive(train, forecast_index, period=12):
    if period < 1 or len(train) < period or len(forecast_index) == 0:
        raise ValueError("Seasonal naive requires a full season and a nonempty forecast index.")
    values = np.resize(train.iloc[-period:].to_numpy(), len(forecast_index))
    return pd.Series(values, index=forecast_index, name="Seasonal naive")


def candidate_specs(dataset):
    specs = {
        "Seasonal naive": ("naive", {}),
        "ARIMA(1, 1, 1)": ("arima", {"order": (1, 1, 1)}),
        "SARIMA(1, 1, 1)x(1, 1, 1, 12)": ("sarima", {"order": (1, 1, 1), "seasonal_order": (1, 1, 1, 12)}),
    }
    if dataset == "a10":
        specs["ARIMA(2, 1, 1)"] = ("arima", {"order": (2, 1, 1)})
        specs["Log-SARIMA(1, 1, 1)x(1, 1, 1, 12)"] = (
            "sarima", {"order": (1, 1, 1), "seasonal_order": (1, 1, 1, 12), "log_transform": True}
        )
    elif dataset == "airpassengers":
        for trend, suffix in (("n", ""), ("c", " [intercept]")):
            specs["SARIMA(1, 0, 1)x(1, 1, 1, 12)" + suffix] = (
                "sarima", {"order": (1, 0, 1), "seasonal_order": (1, 1, 1, 12), "trend": trend}
            )
    else:
        raise ValueError(f"Unknown dataset {dataset!r}.")
    return specs


def evaluate_candidate(name, train, valid, specs):
    kind, kwargs = specs[name]
    if kind == "naive":
        forecast = seasonal_naive(train, valid.index)
        return {**compute_forecast_metrics(valid, forecast), "converged": True}
    fit = fit_evaluate_arima if kind == "arima" else fit_evaluate_sarima
    return fit(train, valid, **kwargs)


def validate_candidates(train, names, evaluator: Callable, horizon=12, n_folds=3):
    folds = list(expanding_folds(train, horizon=horizon, n_folds=n_folds))
    results = []
    for name in names:
        for number, (history, valid) in enumerate(folds, 1):
            row = {"name": name, "fold": number, "train_end": str(history.index[-1].date()),
                   "valid_start": str(valid.index[0].date()), "valid_end": str(valid.index[-1].date())}
            try:
                result = evaluator(name, history, valid)
                row.update({key: result[key] for key in ("RMSE", "MAE", "MAPE", "converged")})
            except (ValueError, np.linalg.LinAlgError) as exc:
                row.update({"converged": False, "error": str(exc)})
            results.append(row)
    ranking = []
    for name in names:
        rows = [row for row in results if row["name"] == name]
        eligible = all(row["converged"] and np.isfinite(row.get("RMSE", np.nan)) for row in rows)
        ranking.append({"name": name, "eligible": bool(eligible),
                        **{f"mean_{metric}": round(float(np.mean([r[metric] for r in rows])), 4)
                           if eligible else None for metric in ("RMSE", "MAE", "MAPE")}})
    ranking.sort(key=lambda row: (not row["eligible"], row["mean_RMSE"] if row["eligible"] else float("inf"), row["name"]))
    selected = next((row["name"] for row in ranking if row["eligible"]), None)
    return {"horizon": horizon, "n_folds": n_folds, "selected": selected, "ranking": ranking, "folds": results}
