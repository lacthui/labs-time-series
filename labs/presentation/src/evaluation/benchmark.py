"""Unified accuracy and system resource benchmarking utilities (MAE, RMSE, MAPE, Time, RAM, VRAM)."""

import time
import tracemalloc
from typing import Any, Callable, Dict, Tuple, TypeVar

import numpy as np

T = TypeVar("T")


def compute_forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and MAPE (%) with identical shape validation."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError(f"Shape mismatch or empty arrays: y_true={yt.shape}, y_pred={yp.shape}")

    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = np.where(np.abs(yt) < 1e-8, 1e-8, np.abs(yt))
    mape = float(np.mean(np.abs(err) / denom) * 100.0)

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE": round(mape, 4),
    }


def _get_cuda_peak_mb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    except ImportError:
        pass
    return 0.0


def _reset_cuda_peak() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def profile_execution(fn: Callable[[], T]) -> Tuple[T, Dict[str, float]]:
    """Run a callable and measure elapsed time (s), peak Python RAM (MB), and peak CUDA VRAM (MB)."""
    _reset_cuda_peak()
    tracemalloc.start()
    start = time.perf_counter()
    try:
        result = fn()
    finally:
        elapsed = time.perf_counter() - start
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    metrics = {
        "Time_s": round(elapsed, 4),
        "Peak_RAM_MB": round(peak_bytes / (1024.0 * 1024.0), 2),
        "Peak_VRAM_MB": _get_cuda_peak_mb(),
    }
    return result, metrics
