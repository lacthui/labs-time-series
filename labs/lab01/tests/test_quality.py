"""Unit tests for L1/L2 data quality (missing imputation & outlier detection)."""

from pathlib import Path

from src.datasets.loader import load_airpassengers
from src.datasets.quality import count_missing, impute_missing, inject_missing_and_outliers
from src.models.outliers import compute_rolling_stats, detect_outliers_iqr, detect_outliers_zscore


def test_missing_imputation_and_outlier_detection(tmp_path: Path) -> None:
    series = load_airpassengers(tmp_path / "air.csv")
    corrupted, meta = inject_missing_and_outliers(series, missing_count=8, outlier_count=3, seed=42)

    assert count_missing(corrupted) == 8

    ffill_series = impute_missing(corrupted, method="ffill")
    interp_series = impute_missing(corrupted, method="interpolate")
    assert count_missing(ffill_series) == 0
    assert count_missing(interp_series) == 0

    rolling_df = compute_rolling_stats(interp_series, window=12)
    assert list(rolling_df.columns) == ["value", "rolling_mean", "rolling_std"]

    z_mask = detect_outliers_zscore(interp_series, threshold=3.0)
    iqr_mask = detect_outliers_iqr(interp_series, multiplier=1.5)
    for pos in meta["outlier_positions"]:
        assert bool(z_mask.iloc[pos]) or bool(iqr_mask.iloc[pos])
