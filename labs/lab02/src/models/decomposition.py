"""STL vs Classical decomposition comparison for Lab 2 (fit on Train only)."""

from typing import Any, Dict

import pandas as pd
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.stattools import acf


def _residual_stats(resid: pd.Series, period: int) -> Dict[str, float]:
    clean = resid.dropna().astype("float64")
    acf_vals = acf(clean, nlags=period, fft=False)
    return {
        "resid_std": round(float(clean.std()), 4),
        "resid_mae": round(float(clean.abs().mean()), 4),
        "resid_acf1": round(float(acf_vals[1]), 4),
        "resid_acf12": round(float(acf_vals[period]), 4),
    }


def compare_stl_vs_classical(series: pd.Series, period: int = 12) -> Dict[str, Any]:
    """Compare STL (robust) with Classical multiplicative and additive decomposition."""
    clean = series.dropna().astype("float64")
    stl_res = STL(clean, period=period, robust=True).fit()
    mul_res = seasonal_decompose(clean, model="multiplicative", period=period)
    add_res = seasonal_decompose(clean, model="additive", period=period)

    valid_idx = mul_res.resid.dropna().index
    stl_resid = pd.Series(stl_res.resid, index=clean.index).loc[valid_idx]
    mul_fitted = (mul_res.trend * mul_res.seasonal).loc[valid_idx]
    add_fitted = (add_res.trend + add_res.seasonal).loc[valid_idx]
    mul_resid = clean.loc[valid_idx] - mul_fitted
    add_resid = clean.loc[valid_idx] - add_fitted

    return {
        "period": int(period),
        "n_aligned": int(len(valid_idx)),
        "stl": _residual_stats(stl_resid, period),
        "classical_multiplicative": _residual_stats(mul_resid, period),
        "classical_additive": _residual_stats(add_resid, period),
        "series": {
            "stl_seasonal": pd.Series(stl_res.seasonal, index=clean.index).loc[valid_idx],
            "classical_seasonal": pd.Series(mul_res.seasonal, index=clean.index).loc[valid_idx],
            "stl_resid": stl_resid,
            "classical_mul_resid": mul_resid,
        },
    }
