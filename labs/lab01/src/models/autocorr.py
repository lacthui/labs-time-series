"""L2 autocorrelation (ACF/PACF) and white noise diagnostics."""

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, pacf


@dataclass(frozen=True)
class AutocorrResult:
    lags: List[int]
    acf_values: List[float]
    pacf_values: List[float]
    confidence_bound: float
    significant_acf_lags: List[int]
    significant_pacf_lags: List[int]
    strongest_acf_lag: int
    strongest_pacf_lag: int


def compute_acf_pacf(
    series: pd.Series,
    nlags: int = 40,
    alpha: float = 0.05,
) -> AutocorrResult:
    """Compute ACF and PACF up to `nlags` with 95% confidence bound (1.96 / sqrt(N))."""
    clean = series.dropna().astype(float)
    n = len(clean)
    if n <= nlags:
        raise ValueError(f"Series length ({n}) must be greater than nlags ({nlags}).")

    # Standard 95% white noise confidence bound (~1.96 / sqrt(N) when alpha=0.05).
    z_crit = 1.96 if abs(alpha - 0.05) < 1e-9 else float(abs(np.quantile(np.random.default_rng(0).standard_normal(100000), 1 - alpha / 2)))
    conf_bound = float(z_crit / np.sqrt(n))

    acf_vals = acf(clean.to_numpy(), nlags=nlags, fft=False)
    pacf_vals = pacf(clean.to_numpy(), nlags=nlags, method="ywm")

    lags = list(range(nlags + 1))
    sig_acf = [lag for lag in range(1, nlags + 1) if abs(acf_vals[lag]) > conf_bound]
    sig_pacf = [lag for lag in range(1, nlags + 1) if abs(pacf_vals[lag]) > conf_bound]

    strongest_acf_lag = int(max(range(1, nlags + 1), key=lambda k: abs(acf_vals[k])))
    strongest_pacf_lag = int(max(range(1, nlags + 1), key=lambda k: abs(pacf_vals[k])))

    return AutocorrResult(
        lags=lags,
        acf_values=[float(v) for v in acf_vals],
        pacf_values=[float(v) for v in pacf_vals],
        confidence_bound=conf_bound,
        significant_acf_lags=sig_acf,
        significant_pacf_lags=sig_pacf,
        strongest_acf_lag=strongest_acf_lag,
        strongest_pacf_lag=strongest_pacf_lag,
    )
