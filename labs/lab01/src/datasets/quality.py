"""L1 data quality utilities: controlled corruption, missing inspection & imputation."""

from typing import Dict, Literal, Tuple

import numpy as np
import pandas as pd


def inject_missing_and_outliers(
    series: pd.Series,
    missing_count: int = 8,
    outlier_count: int = 3,
    seed: int = 42,
) -> Tuple[pd.Series, Dict[str, list]]:
    """Create a corrupted copy with controlled NaNs (excluding index 0) and outliers."""
    if missing_count + outlier_count >= len(series) - 1:
        raise ValueError("Total injected anomalies must be smaller than series length - 1.")

    corrupted = series.astype(float).copy()
    rng = np.random.default_rng(seed)

    # Avoid index 0 so forward-fill has a valid prior observation.
    candidate_positions = np.arange(1, len(corrupted))
    chosen = rng.choice(candidate_positions, size=missing_count + outlier_count, replace=False)
    missing_pos = sorted(int(p) for p in chosen[:missing_count])
    outlier_pos = sorted(int(p) for p in chosen[missing_count:])

    series_std = float(corrupted.std(ddof=0))
    series_mean = float(corrupted.mean())

    for pos in outlier_pos:
        corrupted.iloc[pos] = series_mean + 5.0 * series_std

    for pos in missing_pos:
        corrupted.iloc[pos] = np.nan

    metadata = {
        "missing_positions": missing_pos,
        "missing_timestamps": [str(corrupted.index[p]) for p in missing_pos],
        "outlier_positions": outlier_pos,
        "outlier_timestamps": [str(corrupted.index[p]) for p in outlier_pos],
    }
    return corrupted, metadata


def count_missing(series: pd.Series) -> int:
    """Return total count of NaN values in the series."""
    return int(series.isna().sum())


def replace_outliers_with_nan(series: pd.Series, outlier_mask: pd.Series) -> pd.Series:
    """Replace detected outlier points with NaN so they can be imputed cleanly."""
    cleaned = series.astype(float).copy()
    cleaned[outlier_mask.fillna(False)] = np.nan
    return cleaned


def impute_missing(
    series: pd.Series,
    method: Literal["ffill", "interpolate"] = "ffill",
) -> pd.Series:
    """Impute missing values using forward-fill or linear/time interpolation."""
    if method == "ffill":
        return series.ffill()
    if method == "interpolate":
        interp_method = "time" if isinstance(series.index, pd.DatetimeIndex) else "linear"
        return series.interpolate(method=interp_method)
    raise ValueError(f"Unsupported imputation method: {method!r}")
