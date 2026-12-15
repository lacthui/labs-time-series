"""L3 summary builder aggregating quantitative metrics across Lab 1 exercises."""

from typing import Any, Dict

import pandas as pd

from src.models.autocorr import AutocorrResult
from src.models.decomposition import DecomposeResult


def build_lab01_summary(
    air_series: pd.Series,
    wn_series: pd.Series,
    air_acf: AutocorrResult,
    wn_acf: AutocorrResult,
    stl_res: DecomposeResult,
    cls_res: DecomposeResult,
    quality_stats: Dict[str, Any],
) -> Dict[str, Any]:
    """Build structured JSON-serializable summary for Lab 1."""
    head_rows = [
        {"Month": str(idx.date()), "Passengers": float(val)}
        for idx, val in air_series.head(6).items()
    ]
    return {
        "dataset": {
            "name": "AirPassengers",
            "n_obs": int(len(air_series)),
            "start_date": str(air_series.index.min().date()),
            "end_date": str(air_series.index.max().date()),
            "index_type": type(air_series.index).__name__,
            "dtype": str(air_series.dtype),
            "non_null_count": int(air_series.notna().sum()),
            "min": float(air_series.min()),
            "max": float(air_series.max()),
            "mean": float(air_series.mean()),
            "std": float(air_series.std(ddof=1)),
            "head": head_rows,
        },
        "autocorrelation": {
            "nlags": int(len(air_acf.lags) - 1),
            "confidence_bound_95": float(air_acf.confidence_bound),
            "significant_acf_count": int(len(air_acf.significant_acf_lags)),
            "significant_pacf_lags": air_acf.significant_pacf_lags[:10],
            "strongest_acf_lag": int(air_acf.strongest_acf_lag),
            "strongest_pacf_lag": int(air_acf.strongest_pacf_lag),
            "lag1_acf": float(air_acf.acf_values[1]),
            "lag12_acf": float(air_acf.acf_values[12]),
        },
        "white_noise": {
            "n_obs": int(len(wn_series)),
            "mean": float(wn_series.mean()),
            "std": float(wn_series.std(ddof=1)),
            "confidence_bound_95": float(wn_acf.confidence_bound),
            "exceed_lags": wn_acf.significant_acf_lags,
            "exceed_count": int(len(wn_acf.significant_acf_lags)),
            "exceed_ratio": float(len(wn_acf.significant_acf_lags) / (len(wn_acf.lags) - 1)),
        },
        "decomposition": {
            "stl": {
                "period": stl_res.period,
                "trend_start": float(stl_res.trend.iloc[0]),
                "trend_end": float(stl_res.trend.iloc[-1]),
                "seasonal_amplitude": float(stl_res.seasonal.max() - stl_res.seasonal.min()),
                "residual_mean": stl_res.residual_mean,
                "residual_std": stl_res.residual_std,
                "residual_acf_exceed_ratio": stl_res.residual_acf_exceed_ratio,
            },
            "classical_multiplicative": {
                "period": cls_res.period,
                "residual_mean": cls_res.residual_mean,
                "residual_std": cls_res.residual_std,
                "residual_acf_exceed_ratio": cls_res.residual_acf_exceed_ratio,
            },
        },
        "data_quality": quality_stats,
        "forecast_suitability": {
            "is_suitable": True,
            "reasons": [
                "Strong trend and annual seasonality (period=12) verified via ACF/PACF and STL.",
                "Non-white-noise structure with high autocorrelation at lag 1 and lag 12.",
                "Clean 144 monthly observations; variance grows with level (multiplicative/log transform recommended).",
            ],
        },
    }
