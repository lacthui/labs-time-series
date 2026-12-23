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
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yp - yt
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = np.where(np.abs(yt) < 1e-8, 1e-8, np.abs(yt))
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


def diagnose_residuals(residuals: pd.Series, lb_lags: Tuple[int, ...] = (10, 20)) -> Dict[str, Any]:
    """Run residual mean/std check and Ljung-Box autocorrelation test."""
    res = pd.Series(residuals).dropna().astype("float64")
    # Drop initial transient zeros if seasonal differencing exists
    valid_lags = [l for l in lb_lags if l < len(res) - 1]
    lb_df = acorr_ljungbox(res, lags=valid_lags, return_df=True) if valid_lags else pd.DataFrame()
    lb_pvals = {f"lb_lag_{int(lag)}_pval": round(float(lb_df.loc[lag, "lb_pvalue"]), 4) for lag in valid_lags}

    acf_vals = acf(res, nlags=min(24, len(res) // 2 - 1), fft=False)
    conf = float(1.96 / np.sqrt(len(res)))
    sig_lags = [int(i) for i in range(1, len(acf_vals)) if abs(acf_vals[i]) > conf]

    return {
        "resid_mean": round(float(res.mean()), 4),
        "resid_std": round(float(res.std()), 4),
        "resid_sig_acf_lags": sig_lags,
        "resid_acf": acf_vals,
        "resid_conf_bound": round(conf, 4),
        **lb_pvals,
        "is_white_noise_lb10": bool(lb_pvals.get("lb_lag_10_pval", 0.0) > 0.05),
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
    preds.index = test.index
    metrics = compute_forecast_metrics(test, preds)
    diag = diagnose_residuals(fitted.resid)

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
) -> Dict[str, Any]:
    """Fit SARIMAX on train, diagnose residuals, and evaluate forecast on test."""
    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)
    converged = bool(fitted.mle_retvals.get("converged", True)) if hasattr(fitted, "mle_retvals") else True

    preds = fitted.forecast(steps=len(test))
    preds.index = test.index
    metrics = compute_forecast_metrics(test, preds)
    diag = diagnose_residuals(fitted.resid)

    return {
        "model_name": f"SARIMA{order}x{seasonal_order}",
        "order": f"{order}x{seasonal_order}",
        "aic": round(float(fitted.aic), 2),
        "bic": round(float(fitted.bic), 2),
        "converged": converged,
        **metrics,
        "diagnostics": diag,
        "residuals": fitted.resid,
        "forecast": preds,
    }
