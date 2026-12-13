"""L2 rolling statistics and outlier detection (Z-score & IQR)."""

import pandas as pd


def compute_rolling_stats(series: pd.Series, window: int = 12) -> pd.DataFrame:
    """Compute rolling mean and rolling std for the series."""
    if window <= 1:
        raise ValueError(f"window must be > 1, got {window}")
    return pd.DataFrame(
        {
            "value": series,
            "rolling_mean": series.rolling(window=window).mean(),
            "rolling_std": series.rolling(window=window).std(),
        },
        index=series.index,
    )


def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Return boolean mask where |z-score| > threshold (computed on non-null values)."""
    clean = series.dropna()
    mean = float(clean.mean())
    std = float(clean.std(ddof=0))
    if std == 0.0:
        return pd.Series(False, index=series.index)
    z_scores = (series - mean) / std
    return z_scores.abs().gt(threshold).fillna(False)


def detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """Return boolean mask for points outside [Q1 - k*IQR, Q3 + k*IQR]."""
    clean = series.dropna()
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return ((series < lower) | (series > upper)).fillna(False)
