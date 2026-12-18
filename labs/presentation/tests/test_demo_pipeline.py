"""Unit tests for Seminar Experiment pipeline (Baselines + 4 LLM branches)."""

import numpy as np
import pytest

from src.datasets.demo_data import generate_electricity_demo_series, get_eval_windows
from src.evaluation.benchmark import compute_forecast_metrics, profile_execution
from src.models.demo_models import (
    build_qwen_prompt,
    forecast_one_fits_all,
    forecast_patchtst,
    forecast_sarima,
    forecast_time_llm,
    parse_forecast_numbers,
)


def test_eval_windows_no_leakage() -> None:
    df = generate_electricity_demo_series(total_hours=240, seed=42)
    windows = get_eval_windows(df, horizon=24)
    assert len(windows) == 2
    assert windows[0].name == "normal_regime"
    assert windows[1].name == "heatwave_event"
    assert len(windows[0].test_future) == 24
    assert len(windows[1].test_future) == 24
    assert len(windows[1].train_history) == 240 - 24


def test_compute_metrics_and_profile() -> None:
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 300.0])
    acc = compute_forecast_metrics(y_true, y_pred)
    assert set(acc.keys()) == {"MAE", "RMSE", "MAPE"}
    assert acc["MAE"] > 0

    val, res = profile_execution(lambda: sum(range(1000)))
    assert val == 499500
    assert {"Time_s", "Peak_RAM_MB", "Peak_VRAM_MB"} == set(res.keys())
    assert res["Time_s"] >= 0


def test_patchtst_library_forecast_shape() -> None:
    pytest.importorskip("neuralforecast")
    df = generate_electricity_demo_series(total_hours=180, seed=7)
    train_vals = df["load_mw"].to_numpy()[:156]
    preds = forecast_patchtst(train_vals, horizon=24, input_size=48, max_steps=10)
    assert preds.shape == (24,)
    assert np.all(np.isfinite(preds))


def test_sarima_forecast_shape() -> None:
    pytest.importorskip("statsmodels")
    df = generate_electricity_demo_series(total_hours=180, seed=7)
    train_vals = df["load_mw"].to_numpy()[:156]
    preds = forecast_sarima(train_vals, horizon=24, order=(1, 0, 1), seasonal_order=(0, 0, 0, 0))
    assert preds.shape == (24,)
    assert np.all(np.isfinite(preds))


def test_branch2_and_branch3_gpt2_wrappers() -> None:
    transformers = pytest.importorskip("transformers")
    cfg = transformers.GPT2Config(vocab_size=512, n_positions=64, n_embd=32, n_layer=2, n_head=4)
    tiny_gpt2 = transformers.GPT2Model(cfg)

    df = generate_electricity_demo_series(total_hours=160, seed=7)
    train_vals = df["load_mw"].to_numpy()[:136]

    p_ofa = forecast_one_fits_all(train_vals, horizon=24, lookback=48, epochs=2, gpt2_model=tiny_gpt2, device="cpu")
    p_tllm = forecast_time_llm(train_vals, horizon=24, lookback=48, epochs=2, gpt2_model=tiny_gpt2, device="cpu")
    assert p_ofa.shape == (24,) and np.all(np.isfinite(p_ofa))
    assert p_tllm.shape == (24,) and np.all(np.isfinite(p_tllm))


def test_qwen_prompt_and_parser() -> None:
    hist = np.array([310.5, 320.0, 330.2])
    prompt_no_ctx = build_qwen_prompt(hist, horizon=4, context_text=None)
    prompt_ctx = build_qwen_prompt(hist, horizon=4, context_text="Nắng nóng 39 độ C")
    assert "Nắng nóng 39 độ C" not in prompt_no_ctx
    assert "Nắng nóng 39 độ C" in prompt_ctx

    parsed = parse_forecast_numbers("Dự báo: 340.5, 355.0, 360.2", horizon=4, fallback_value=300.0)
    assert parsed.shape == (4,)
    assert parsed.tolist() == [340.5, 355.0, 360.2, 360.2]
