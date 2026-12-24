"""Dataset loader and chronological anti-leakage splitter for Lab 2 (Monthly Retail Sales a10.csv)."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

A10_URL = "https://raw.githubusercontent.com/selva86/datasets/master/a10.csv"
AIR_PASSENGERS_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"


def load_retail_sales_a10(
    cache_path: Optional[Path] = None,
    url: str = A10_URL,
) -> pd.Series:
    """Load Monthly Retail Sales (a10.csv), parse date as DatetimeIndex, and return float64 Series."""
    if cache_path is not None and cache_path.exists():
        df = pd.read_csv(cache_path)
    else:
        df = pd.read_csv(url)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache_path, index=False)

    return _to_monthly_series(df, date_column="date", value_column="value", name="retail_sales")


def load_air_passengers(
    cache_path: Optional[Path] = None,
    url: str = AIR_PASSENGERS_URL,
) -> pd.Series:
    """Load the monthly AirPassengers dataset as a validated float64 Series."""
    if cache_path is not None and cache_path.exists():
        df = pd.read_csv(cache_path)
    else:
        df = pd.read_csv(url)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache_path, index=False)
    return _to_monthly_series(df, date_column="Month", value_column="Passengers", name="air_passengers")


def _to_monthly_series(
    df: pd.DataFrame,
    date_column: str,
    value_column: str,
    name: str,
) -> pd.Series:
    """Validate date/value columns and return an ordered monthly series."""
    if date_column not in df or value_column not in df:
        raise ValueError(f"Dataset must contain {date_column!r} and {value_column!r} columns.")
    parsed_dates = pd.to_datetime(df[date_column], errors="raise")
    if parsed_dates.duplicated().any():
        raise ValueError("Dataset contains duplicate timestamps.")
    ordered = df.assign(_date=parsed_dates).sort_values("_date").set_index("_date")
    series = pd.to_numeric(ordered[value_column], errors="raise").astype("float64")
    if series.empty or series.isna().any():
        raise ValueError("Dataset must contain non-missing target values.")
    expected_index = pd.date_range(start=series.index[0], periods=len(series), freq="MS")
    if not series.index.equals(expected_index):
        raise ValueError("Dataset timestamps must be consecutive month starts.")
    series.index = expected_index.rename(series.index.name)
    series.name = name
    return series


def inspect_series_summary(series: pd.Series) -> Dict[str, object]:
    """Compute basic EDA summary statistics for a univariate time series."""
    return {
        "n_obs": int(len(series)),
        "start_date": str(series.index.min().date()),
        "end_date": str(series.index.max().date()),
        "missing_count": int(series.isna().sum()),
        "min": round(float(series.min()), 4),
        "max": round(float(series.max()), 4),
        "mean": round(float(series.mean()), 4),
        "std": round(float(series.std()), 4),
    }


def chronological_train_test_split(
    series: pd.Series,
    train_ratio: float = 0.8,
) -> Tuple[pd.Series, pd.Series, Dict[str, object]]:
    """Split time series chronologically without shuffling."""
    if not (0.5 <= train_ratio < 1.0):
        raise ValueError(f"train_ratio must be in [0.5, 1.0), got {train_ratio}")
    if not series.index.is_monotonic_increasing:
        raise ValueError("Series index must be strictly chronological.")

    split_idx = int(len(series) * train_ratio)
    train = series.iloc[:split_idx].copy()
    test = series.iloc[split_idx:].copy()
    meta = {
        "train_size": int(len(train)),
        "test_size": int(len(test)),
        "train_start": str(train.index.min().date()),
        "train_end": str(train.index.max().date()),
        "test_start": str(test.index.min().date()),
        "test_end": str(test.index.max().date()),
    }
    return train, test, meta


def detect_iqr_outliers(series: pd.Series, multiplier: float = 1.5) -> Dict[str, object]:
    """Detect outliers with the IQR rule [Q1 - k*IQR, Q3 + k*IQR] without modifying the series."""
    clean = series.dropna().astype("float64")
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    mask = (clean < lower) | (clean > upper)
    outliers = clean[mask]
    return {
        "multiplier": float(multiplier),
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_bound": round(lower, 4),
        "upper_bound": round(upper, 4),
        "count": int(len(outliers)),
        "dates": [str(idx.date()) for idx in outliers.index],
        "values": [round(float(val), 4) for val in outliers.values],
    }
