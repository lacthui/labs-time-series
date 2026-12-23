"""Unit tests for L1 loader (AirPassengers & synthetic White Noise)."""

from pathlib import Path

import pandas as pd

from src.datasets.loader import generate_white_noise, load_airpassengers


def test_load_airpassengers_caches_and_sorts(tmp_path: Path) -> None:
    cache_file = tmp_path / "airpassengers.csv"
    series = load_airpassengers(cache_file)
    assert cache_file.exists()
    assert len(series) == 144
    assert isinstance(series.index, pd.DatetimeIndex)
    assert series.index.is_monotonic_increasing
    assert int(series.isna().sum()) == 0


def test_generate_white_noise_reproducible() -> None:
    wn_a = generate_white_noise(n=1000, seed=42)
    wn_b = generate_white_noise(n=1000, seed=42)
    assert len(wn_a) == 1000
    assert (wn_a == wn_b).all()
    assert abs(float(wn_a.mean())) < 0.1
