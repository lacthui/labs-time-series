"""L4 end-to-end execution pipeline for Lab 1."""

from pathlib import Path
from typing import Any, Dict, Tuple, Union

from src.datasets.loader import generate_white_noise, load_airpassengers
from src.datasets.quality import (
    count_missing,
    impute_missing,
    inject_missing_and_outliers,
    replace_outliers_with_nan,
)
from src.evaluation.plots import generate_all_figures
from src.models.autocorr import compute_acf_pacf
from src.models.decomposition import decompose_series
from src.models.outliers import compute_rolling_stats, detect_outliers_iqr
from src.predict.summary import build_lab01_summary
from src.utils.config import load_config
from src.utils.io import write_json
from src.utils.provenance import create_run
from src.utils.seed import set_global_seed


def run_lab01_pipeline(
    config_path: Union[str, Path] = "config/default_config.yaml",
    base_dir: Union[str, Path, None] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Run all 6 Lab 1 exercises and save artifacts to outputs/runs/<run_id>/."""
    root = Path(base_dir).resolve() if base_dir is not None else Path(__file__).resolve().parents[2]
    cfg_file = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    cfg = load_config(cfg_file)

    set_global_seed(cfg.training.seed, deterministic=cfg.training.deterministic)
    params = cfg.domain_params

    nlags = int(params.get("max_lags", 40))
    alpha = float(params.get("confidence_alpha", 0.05))
    period = int(params.get("seasonal_period", 12))
    rolling_window = int(params.get("rolling_window", 12))
    wn_n = int(params.get("white_noise_n", 1000))
    z_thresh = float(params.get("zscore_threshold", 3.0))
    iqr_mult = float(params.get("iqr_multiplier", 1.5))
    missing_n = int(params.get("missing_inject_count", 8))
    outlier_n = int(params.get("outlier_inject_count", 3))

    air_path = root / cfg.data.raw_dir / "airpassengers.csv"
    air_series = load_airpassengers(air_path)
    wn_series = generate_white_noise(n=wn_n, seed=cfg.training.seed)

    air_acf = compute_acf_pacf(air_series, nlags=nlags, alpha=alpha)
    wn_acf = compute_acf_pacf(wn_series, nlags=nlags, alpha=alpha)

    stl_res = decompose_series(air_series, method="stl", period=period)
    cls_res = decompose_series(air_series, method="classical", model="multiplicative", period=period)

    corrupted, inject_meta = inject_missing_and_outliers(
        air_series, missing_count=missing_n, outlier_count=outlier_n, seed=cfg.training.seed
    )
    missing_before = count_missing(corrupted)
    # Phat hien outlier bang IQR TRƯỚC khi xu ly missing
    iqr_mask = detect_outliers_iqr(corrupted, multiplier=iqr_mult)

    # Loai bo outlier (dua ve NaN) roi moi xu ly missing bang ffill & interpolate
    no_outlier_series = replace_outliers_with_nan(corrupted, iqr_mask)
    ffill_series = impute_missing(no_outlier_series, method="ffill")
    interp_series = impute_missing(no_outlier_series, method="interpolate")

    rolling_df = compute_rolling_stats(air_series, window=rolling_window)

    quality_stats = {
        "injected_missing": missing_before,
        "missing_after_ffill": count_missing(ffill_series),
        "missing_after_interpolate": count_missing(interp_series),
        "injected_outliers": outlier_n,
        "iqr_detected_count": int(iqr_mask.sum()),
        "injected_missing_timestamps": inject_meta["missing_timestamps"],
        "injected_outlier_timestamps": inject_meta["outlier_timestamps"],
    }

    summary = build_lab01_summary(
        air_series=air_series,
        wn_series=wn_series,
        air_acf=air_acf,
        wn_acf=wn_acf,
        stl_res=stl_res,
        cls_res=cls_res,
        quality_stats=quality_stats,
    )

    ctx = create_run(runs_base_dir=root / cfg.outputs.runs_dir, config=cfg)
    figures_map = generate_all_figures(
        figures_dir=ctx.plots_dir,
        air_series=air_series,
        wn_series=wn_series,
        air_acf=air_acf,
        wn_acf=wn_acf,
        stl_res=stl_res,
        cls_res=cls_res,
        corrupted=corrupted,
        ffill_series=ffill_series,
        interp_series=interp_series,
        outlier_mask=iqr_mask,
        rolling_df=rolling_df,
        nlags=nlags,
        rolling_window=rolling_window,
        iqr_multiplier=iqr_mult,
    )
    summary["figures"] = figures_map
    summary["run_id"] = ctx.run_id
    write_json(ctx.metrics_dir / "summary.json", summary)
    return ctx.run_dir, summary


if __name__ == "__main__":
    out_dir, result = run_lab01_pipeline()
    print(f"[PASS] Lab 1 run completed: {out_dir}")
