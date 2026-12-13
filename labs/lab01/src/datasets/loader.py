"""L1 dataset loaders for Lab 1 (AirPassengers & synthetic White Noise)."""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


_AIRPASSENGERS_FALLBACK_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
)


def _fetch_airpassengers_dataframe() -> pd.DataFrame:
    """Load AirPassengers from statsmodels or fallback URL."""
    try:
        import statsmodels.api as sm

        dataset = sm.datasets.get_rdataset("AirPassengers", "datasets")
        raw = dataset.data.copy()
        # statsmodels returns fractional years like 1949.0, 1949.0833...
        start = pd.Timestamp("1949-01-01")
        dates = pd.date_range(start=start, periods=len(raw), freq="MS")
        return pd.DataFrame({"Month": dates.strftime("%Y-%m"), "Passengers": raw["value"].astype(int).values})
    except Exception:
        df = pd.read_csv(_AIRPASSENGERS_FALLBACK_URL)
        return df.rename(columns={"Months": "Month", "Passengers": "Passengers"})


def load_airpassengers(path: Optional[Path] = None) -> pd.Series:
    """Load monthly AirPassengers series with a sorted DatetimeIndex.

    If `path` is provided and does not exist, caches the dataset to `path`.
    """
    if path is not None:
        csv_path = Path(path)
        if csv_path.exists():
            df = pd.read_csv(csv_path)
        else:
            df = _fetch_airpassengers_dataframe()
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(csv_path, index=False)
    else:
        df = _fetch_airpassengers_dataframe()

    date_col = "Month" if "Month" in df.columns else df.columns[0]
    val_col = "Passengers" if "Passengers" in df.columns else df.columns[1]

    idx = pd.to_datetime(df[date_col])
    series = pd.Series(df[val_col].astype(float).to_numpy(), index=idx, name="Passengers")
    series.index.name = "Month"
    series = series.sort_index()
    return series


def generate_white_noise(n: int = 1000, seed: int = 42) -> pd.Series:
    """Generate a synthetic Gaussian white noise series N(0, 1) with length `n`."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    rng = np.random.default_rng(seed)
    values = rng.standard_normal(n)
    idx = pd.RangeIndex(start=0, stop=n, name="step")
    return pd.Series(values, index=idx, name="WhiteNoise")
