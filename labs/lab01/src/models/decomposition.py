"""L2 time-series decomposition (STL and classical decomposition)."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.stattools import acf


@dataclass(frozen=True)
class DecomposeResult:
    method: str
    model: str
    period: int
    observed: pd.Series
    trend: pd.Series
    seasonal: pd.Series
    residual: pd.Series
    residual_mean: float
    residual_std: float
    residual_acf_exceed_ratio: float


def decompose_series(
    series: pd.Series,
    method: Literal["stl", "classical"] = "stl",
    model: Literal["additive", "multiplicative"] = "multiplicative",
    period: int = 12,
) -> DecomposeResult:
    """Decompose time series into Observed, Trend, Seasonal, and Residual."""
    clean = series.dropna().astype(float)
    if len(clean) < 2 * period:
        raise ValueError(f"Series length ({len(clean)}) must be >= 2 * period ({2 * period}).")

    if method == "stl":
        res = STL(clean, period=period, robust=True).fit()
        used_model = "additive"
    elif method == "classical":
        res = seasonal_decompose(clean, model=model, period=period, extrapolate_trend="period")
        used_model = model
    else:
        raise ValueError(f"Unsupported decomposition method: {method!r}")

    resid_clean = res.resid.dropna()
    nlags = min(24, max(1, len(resid_clean) // 3))
    resid_acf = acf(resid_clean.to_numpy(), nlags=nlags, fft=False)
    conf = 1.96 / np.sqrt(len(resid_clean))
    exceed_count = sum(1 for lag in range(1, nlags + 1) if abs(resid_acf[lag]) > conf)

    return DecomposeResult(
        method=method,
        model=used_model,
        period=period,
        observed=clean,
        trend=res.trend,
        seasonal=res.seasonal,
        residual=res.resid,
        residual_mean=float(resid_clean.mean()),
        residual_std=float(resid_clean.std(ddof=1)),
        residual_acf_exceed_ratio=float(exceed_count / nlags),
    )
