"""Contamination-free demo dataset generator with normal and event-driven windows."""

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EvalWindow:
    """Container for a single chronological evaluation window."""

    name: str
    train_history: np.ndarray
    test_future: np.ndarray
    context_text: str


def generate_electricity_demo_series(
    total_hours: int = 720,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic hourly electricity load series with a scheduled heatwave event.

    The final 24 hours contain a sharp heatwave surge (+22% peak load) that cannot be
    inferred from historical numerical seasonality alone without exogenous weather context.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-06-01 00:00:00", periods=total_hours, freq="h")
    hours = np.arange(total_hours, dtype=np.float64)

    base_load = 320.0 + 0.03 * hours
    daily_cycle = 65.0 * np.sin(2.0 * np.pi * (hours - 7.0) / 24.0)
    weekly_cycle = np.where((idx.dayofweek >= 5), -25.0, 10.0)
    noise = rng.normal(0.0, 6.0, size=total_hours)

    load = base_load + daily_cycle + weekly_cycle + noise

    # Inject exogenous heatwave shock in the final 24 hours (test event window)
    event_mask = np.zeros(total_hours, dtype=bool)
    event_mask[-24:] = True
    daytime_surge = np.maximum(0.0, np.sin(2.0 * np.pi * (hours[-24:] - 7.0) / 24.0))
    load[-24:] = load[-24:] + 75.0 * daytime_surge + 25.0

    return pd.DataFrame(
        {
            "timestamp": idx,
            "load_mw": np.round(load, 2),
            "is_heatwave_event": event_mask,
        }
    )


def get_eval_windows(df: pd.DataFrame, horizon: int = 24) -> List[EvalWindow]:
    """Extract chronological evaluation windows without data leakage."""
    values = df["load_mw"].to_numpy(dtype=np.float64)
    n = len(values)
    if n < horizon * 4:
        raise ValueError("Series is too short for two evaluation windows.")

    # Window 1: Normal regime (24h before the final 24h)
    normal_end = n - horizon
    w_normal = EvalWindow(
        name="normal_regime",
        train_history=values[: normal_end - horizon],
        test_future=values[normal_end - horizon : normal_end],
        context_text="Thời tiết ổn định, nhiệt độ 27-30 độ C, ngày làm việc bình thường.",
    )

    # Window 2: Exogenous heatwave event (final 24h), context issued BEFORE forecast start
    w_event = EvalWindow(
        name="heatwave_event",
        train_history=values[: n - horizon],
        test_future=values[n - horizon :],
        context_text=(
            "Cảnh báo khí tượng phát hành trước 00:00: 24 giờ tới bước vào đợt nắng nóng "
            "cực đoan 39-40 độ C, dự kiến phụ tải điều hòa ban ngày tăng thêm khoảng +20% đến +25%."
        ),
    )
    return [w_normal, w_event]
