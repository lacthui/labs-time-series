"""Generate supplementary v15 AirPassengers figures from the same Train split."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.loader import chronological_train_test_split, load_air_passengers
from src.evaluation.plots import plot_acf_pacf_stationary, plot_raw_series, plot_stl_vs_classical
from src.models.decomposition import compare_stl_vs_classical
from src.models.stationarity import apply_differencing, compute_acf_pacf_values
from src.utils.config import load_config


def main() -> None:
    cache = ROOT / "outputs" / "cache" / "airline-passengers.csv"
    if not cache.is_file():
        raise FileNotFoundError(f"AirPassengers cache is required: {cache}")
    cfg = load_config(ROOT / "config" / "default_config.yaml")
    period = int(cfg.domain_params["seasonal_period"])
    series = load_air_passengers(cache_path=cache)
    train, _, _ = chronological_train_test_split(series, train_ratio=cfg.data.train_ratio)
    differenced = apply_differencing(train, d=0, D=1, s=period)
    values = compute_acf_pacf_values(differenced, nlags=36)
    output = ROOT / "notebooks" / "assets" / "airpassengers_acf_pacf_diff12.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    plot_raw_series(train, "AirPassengers: chuỗi gốc trên Train", output.parent / "airpassengers_raw_train.png",
                    "Số hành khách")
    plot_acf_pacf_stationary(values, f"AirPassengers (d=0, D=1, s={period})", output, compact=True)
    comparison = compare_stl_vs_classical(train, period=period)
    plot_stl_vs_classical(comparison, output.parent / "airpassengers_stl_vs_classical.png")
    print(f"[INFO] Saved {output}")


if __name__ == "__main__":
    main()
