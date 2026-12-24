"""ARIMA and SARIMA model fitting, residual diagnostics, and forecasting evaluation."""

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf


def compute_forecast_metrics(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and max error diagnostics."""
    if not y_true.index.equals(y_pred.index) or len(y_true) == 0:
        raise ValueError("Forecast and target index must match and be nonempty.")
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if not np.isfinite(yt).all() or not np.isfinite(yp).all() or (yt == 0).any():
        raise ValueError("Metrics require finite values and nonzero targets for MAPE.")
    err = yp - yt
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = np.abs(yt)
    mape = float(np.mean(abs_err / denom) * 100.0)

    max_idx = int(np.argmax(abs_err))
    max_date = str(y_true.index[max_idx].date())

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE": round(mape, 4),
        "max_abs_error": round(float(abs_err[max_idx]), 4),
        "max_error_date": max_date,
    }


def diagnose_residuals(
    residuals: pd.Series,
    lb_lags: Tuple[int, ...] = (10, 20),
    burn_in: int = 0,
    model_df: int = 0,
) -> Dict[str, Any]:
    """Check residuals after model initialization and adjust Ljung-Box degrees of freedom."""
    if burn_in < 0 or model_df < 0:
        raise ValueError("burn_in and model_df must be non-negative.")
    res = pd.Series(residuals).dropna().astype("float64").iloc[burn_in:]
    if res.empty:
        raise ValueError("Residual series is empty after applying burn-in.")
    valid_lags = [lag for lag in lb_lags if model_df < lag < len(res)]
    lb_df = (
        acorr_ljungbox(res, lags=valid_lags, model_df=model_df, return_df=True)
        if valid_lags
        else pd.DataFrame()
    )
    lb_pvals = {f"lb_lag_{int(lag)}_pval": float(lb_df.loc[lag, "lb_pvalue"]) for lag in valid_lags}

    acf_vals = acf(res, nlags=min(24, len(res) // 2 - 1), fft=False)
    conf = float(1.96 / np.sqrt(len(res)))
    sig_lags = [int(i) for i in range(1, len(acf_vals)) if abs(acf_vals[i]) > conf]

    return {
        "resid_mean": round(float(res.mean()), 4),
        "resid_std": round(float(res.std()), 4),
        "resid_count": int(len(res)),
        "burn_in": int(burn_in),
        "model_df": int(model_df),
        "resid_sig_acf_lags": sig_lags,
        "resid_acf": acf_vals,
        "resid_conf_bound": round(conf, 4),
        **lb_pvals,
        "is_white_noise": bool(
            all(lb_pvals.get(f"lb_lag_{lag}_pval", 0.0) >= 0.05 for lag in (10, 20))
        ),
    }


def fit_evaluate_arima(
    train: pd.Series,
    test: pd.Series,
    order: Tuple[int, int, int],
) -> Dict[str, Any]:
    """Fit ARIMA(p,d,q) on train, diagnose residuals, and evaluate forecast on test."""
    model = ARIMA(train, order=order)
    fitted = model.fit()
    converged = bool(fitted.mle_retvals.get("converged", True)) if hasattr(fitted, "mle_retvals") else True

    preds = fitted.forecast(steps=len(test))
    metrics = compute_forecast_metrics(test, preds)
    diag = diagnose_residuals(fitted.resid, burn_in=order[1], model_df=order[0] + order[2])

    return {
        "model_name": f"ARIMA{order}",
        "order": str(order),
        "aic": round(float(fitted.aic), 2),
        "bic": round(float(fitted.bic), 2),
        "converged": converged,
        **metrics,
        "diagnostics": diag,
        "residuals": fitted.resid,
        "forecast": preds,
    }


def fit_evaluate_sarima(
    train: pd.Series,
    test: pd.Series,
    order: Tuple[int, int, int] = (1, 1, 1),
    seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 12),
    log_transform: bool = False,
    trend: str = "n",
) -> Dict[str, Any]:
    """Fit SARIMAX on train and evaluate a fixed-origin forecast on test."""
    if log_transform and (train <= 0).any():
        raise ValueError("Log-SARIMA requires strictly positive train observations.")
    model_train = np.log(train.astype("float64")) if log_transform else train
    model = SARIMAX(
        model_train,
        order=order,
        seasonal_order=seasonal_order,
        trend=trend,
        enforce_stationarity=True,
        enforce_invertibility=True,
    )
    fitted = model.fit(disp=False)
    converged = bool(fitted.mle_retvals.get("converged", True)) if hasattr(fitted, "mle_retvals") else True

    preds = fitted.forecast(steps=len(test))
    if log_transform:
        preds = np.exp(preds)
    metrics = compute_forecast_metrics(test, preds)
    p, d, q = order
    seasonal_p, seasonal_d, seasonal_q, period = seasonal_order
    burn_in = d + period * seasonal_d
    model_df = p + q + seasonal_p + seasonal_q
    diag = diagnose_residuals(fitted.resid, burn_in=burn_in, model_df=model_df)

    return {
        "model_name": f"{'Log-' if log_transform else ''}SARIMA{order}x{seasonal_order}{' [intercept]' if trend == 'c' else ''}",
        "order": f"{order}x{seasonal_order}",
        "log_transform": log_transform,
        "aic": round(float(fitted.aic), 2),
        "bic": round(float(fitted.bic), 2),
        "converged": converged,
        **metrics,
        "diagnostics": diag,
        "residuals": fitted.resid,
        "forecast": preds,
    }
