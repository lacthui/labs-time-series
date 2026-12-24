"""Stationarity testing (ADF), differencing, and ACF/PACF analysis utilities."""

from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf


def run_adf_test(series: pd.Series, name: str = "series") -> Dict[str, object]:
    """Run Augmented Dickey-Fuller test and return structured summary."""
    clean = series.dropna().astype("float64")
    stat, p_val, used_lag, n_obs, crit_vals, _ = adfuller(clean, autolag="AIC", store=False, regresults=False)
    return {
        "name": name,
        "adf_stat": round(float(stat), 4),
        "p_value": float(p_val),
        "p_value_rounded": round(float(p_val), 6),
        "used_lag": int(used_lag),
        "n_obs": int(n_obs),
        "crit_1pct": round(float(crit_vals["1%"]), 4),
        "crit_5pct": round(float(crit_vals["5%"]), 4),
        "crit_10pct": round(float(crit_vals["10%"]), 4),
        "is_stationary": bool(p_val < 0.05),
    }


def format_kpss_pvalue(p_value: float) -> str:
    """Format KPSS table boundaries as bounds on the p-value."""
    if p_value <= 0.01:
        return "≤0.01"
    if p_value >= 0.1:
        return "≥0.1"
    return f"={p_value:.4g}"


def run_kpss_test(series: pd.Series, name: str = "series", regression: str = "c") -> Dict[str, object]:
    """Run KPSS stationarity test (H0: series is stationary) to cross-check ADF."""
    import warnings

    clean = series.dropna().astype("float64")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        stat, p_val, n_lags, crit_vals = kpss(clean, regression=regression, nlags="auto")
    return {
        "name": name,
        "kpss_stat": round(float(stat), 4),
        "kpss_pvalue": round(float(p_val), 4),
        "kpss_crit_5pct": round(float(crit_vals["5%"]), 4),
        "kpss_is_stationary": bool(p_val >= 0.05),
    }


def apply_log_transform(series: pd.Series) -> pd.Series:
    """Apply natural log transform to stabilize multiplicative seasonal variance."""
    clean = series.astype("float64")
    if (clean <= 0).any():
        raise ValueError("Series must be strictly positive for log transform.")
    return np.log(clean)


def apply_differencing(
    series: pd.Series,
    d: int = 1,
    D: int = 0,
    s: int = 12,
) -> pd.Series:
    """Apply regular differencing (order d) and optional seasonal differencing (order D, period s)."""
    out = series.copy().astype("float64")
    for _ in range(d):
        out = out.diff()
    for _ in range(D):
        out = out.diff(s)
    return out.dropna()


def compute_acf_pacf_values(series: pd.Series, nlags: int = 36, alpha: float = 0.05) -> Dict[str, object]:
    """Compute ACF/PACF with flat White Noise band and Bartlett funnel band for ACF."""
    clean = series.dropna().astype("float64")
    max_lags = min(nlags, max(1, len(clean) // 2 - 1))
    acf_result = acf(clean, nlags=max_lags, fft=False, alpha=alpha, bartlett_confint=True)
    if isinstance(acf_result, tuple):
        acf_vals, bartlett_ci = acf_result[0], np.asarray(acf_result[1], dtype="float64")
    else:
        acf_vals = acf_result
        bartlett_ci = None
    pacf_vals = pacf(clean, nlags=max_lags, method="ywm")
    conf_bound = float(norm.ppf(1 - alpha / 2) / np.sqrt(len(clean)))

    if bartlett_ci is None or len(bartlett_ci) != len(acf_vals):
        bartlett_lower = np.full(len(acf_vals), -conf_bound)
        bartlett_upper = np.full(len(acf_vals), conf_bound)
    else:
        half_width = (bartlett_ci[:, 1] - bartlett_ci[:, 0]) / 2
        bartlett_lower = -half_width
        bartlett_upper = half_width

    sig_acf = [int(i) for i in range(1, len(acf_vals)) if abs(acf_vals[i]) > conf_bound]
    sig_acf_bartlett = [
        int(i) for i in range(1, len(acf_vals)) if abs(acf_vals[i]) > float(bartlett_upper[i])
    ]
    sig_pacf = [int(i) for i in range(1, len(pacf_vals)) if abs(pacf_vals[i]) > conf_bound]

    return {
        "nlags": int(max_lags),
        "conf_bound": round(conf_bound, 4),
        "acf": acf_vals,
        "pacf": pacf_vals,
        "bartlett_lower": bartlett_lower,
        "bartlett_upper": bartlett_upper,
        "sig_acf_lags": sig_acf,
        "sig_acf_bartlett_lags": sig_acf_bartlett,
        "sig_pacf_lags": sig_pacf,
    }
