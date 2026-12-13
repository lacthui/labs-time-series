"""Unit tests for L2 ACF/PACF and White Noise diagnostics."""

from pathlib import Path

from src.datasets.loader import generate_white_noise, load_airpassengers
from src.models.autocorr import compute_acf_pacf


def test_white_noise_acf_stays_mostly_within_95_confidence() -> None:
    wn = generate_white_noise(n=1000, seed=42)
    res = compute_acf_pacf(wn, nlags=40, alpha=0.05)
    assert len(res.acf_values) == 41
    assert len(res.pacf_values) == 41
    exceed_ratio = len(res.significant_acf_lags) / 40.0
    assert exceed_ratio <= 0.10


def test_airpassengers_shows_strong_lag1_and_seasonal_lags(tmp_path: Path) -> None:
    series = load_airpassengers(tmp_path / "air.csv")
    res = compute_acf_pacf(series, nlags=40, alpha=0.05)
    assert 1 in res.significant_acf_lags
    assert 12 in res.significant_acf_lags
    assert res.strongest_acf_lag == 1
