"""Vietnamese visualization helpers for Lab 2 (ADF, differencing, ACF/PACF, residuals, forecast)."""

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["axes.unicode_minus"] = False


def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.35)


def plot_overview_eda(series: pd.Series, out_path: Path) -> None:
    """Plot raw Retail Sales a10.csv with 12-month rolling mean and std band."""
    fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
    rm = series.rolling(12).mean()
    rs = series.rolling(12).std()
    ax.plot(series.index, series.values, color="#0F4C5C", linewidth=1.8, label="Doanh số gốc (a10.csv)")
    ax.plot(rm.index, rm.values, color="#D95D39", linewidth=2.2, label="Trung bình trượt 12 tháng (Rolling Mean)")
    ax.fill_between(rm.index, rm - rs, rm + rs, color="#D95D39", alpha=0.14, label="Dải +/- 1 Std (12 tháng)")
    _style_ax(ax, "Bài 1: Khám phá Chuỗi Thời gian Monthly Retail Sales (a10.csv)", "Thời gian (Tháng)", "Doanh số")
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_differencing_and_adf(
    raw_series: pd.Series,
    diff1_series: pd.Series,
    adf_raw: Dict[str, object],
    adf_diff1: Dict[str, object],
    out_path: Path,
) -> None:
    """Plot raw vs first-order differenced series with ADF statistics annotated."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), dpi=150, sharex=False)

    raw_status = "Đạt dừng" if adf_raw["is_stationary"] else "Không dừng"
    diff1_status = "Đạt dừng" if adf_diff1["is_stationary"] else "Chưa dừng (còn mùa vụ s=12)"

    axes[0].plot(raw_series.index, raw_series.values, color="#0F4C5C", linewidth=1.8)
    _style_ax(
        axes[0],
        f"Bài 2: Chuỗi Gốc (ADF = {adf_raw['adf_stat']}, p-value = {adf_raw['p_value_rounded']} -> {raw_status})",
        "Thời gian",
        "Giá trị gốc",
    )

    axes[1].plot(diff1_series.index, diff1_series.values, color="#D95D39", linewidth=1.5)
    axes[1].axhline(0.0, color="#1C1917", linestyle="--", linewidth=1.0, alpha=0.7)
    _style_ax(
        axes[1],
        f"Bài 3: Sau Sai phân Bậc 1 d=1 (ADF = {adf_diff1['adf_stat']}, p-value = {adf_diff1['p_value_rounded']} -> {diff1_status})",
        "Thời gian",
        "Sai phân bậc 1",
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_acf_pacf_stationary(
    acf_pacf_info: Dict[str, object],
    title_prefix: str,
    out_path: Path,
) -> None:
    """Plot ACF and PACF stems with 95% confidence band."""
    acf_vals = acf_pacf_info["acf"]
    pacf_vals = acf_pacf_info["pacf"]
    bound = float(acf_pacf_info["conf_bound"])
    lags = np.arange(len(acf_vals))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    for ax, vals, name in [
        (axes[0], acf_vals, f"{title_prefix}: Hàm Tự tương quan (ACF)"),
        (axes[1], pacf_vals, f"{title_prefix}: Hàm Tự tương quan Riêng phần (PACF)"),
    ]:
        ax.stem(lags, vals, linefmt="#0F4C5C", markerfmt="o", basefmt=" ")
        ax.axhline(0.0, color="#1C1917", linewidth=1.0)
        ax.axhspan(-bound, bound, color="#0F4C5C", alpha=0.14, label=f"Dải tin cậy 95% (+/-{bound})")
        _style_ax(ax, name, "Độ trễ (Lag)", "Hệ số tương quan")
        ax.set_ylim(-1.05, 1.05)
        ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_residual_diagnostics(
    model_res: Dict[str, object],
    out_path: Path,
) -> None:
    """Plot residual series over time, residual ACF, and distribution histogram."""
    resid = pd.Series(model_res["residuals"]).dropna()
    diag = model_res["diagnostics"]
    acf_vals = diag["resid_acf"]
    bound = float(diag["resid_conf_bound"])
    lags = np.arange(len(acf_vals))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)

    axes[0].plot(resid.index, resid.values, color="#0F4C5C", linewidth=1.3)
    axes[0].axhline(0.0, color="#D95D39", linestyle="--", linewidth=1.2)
    _style_ax(
        axes[0],
        f"Phần dư {model_res['model_name']} (Mean={diag['resid_mean']})",
        "Thời gian",
        "Residual",
    )

    axes[1].stem(lags, acf_vals, linefmt="#0F4C5C", markerfmt="o", basefmt=" ")
    axes[1].axhline(0.0, color="#1C1917", linewidth=1.0)
    axes[1].axhspan(-bound, bound, color="#0F4C5C", alpha=0.14, label=f"+/-{bound}")
    _style_ax(
        axes[1],
        f"ACF Phần dư (Ljung-Box p={diag.get('lb_lag_10_pval', 'N/A')})",
        "Lag",
        "ACF",
    )
    axes[1].set_ylim(-1.05, 1.05)
    axes[1].legend(loc="upper right", fontsize=9)

    axes[2].hist(resid.values, bins=18, color="#D95D39", alpha=0.75, edgecolor="white")
    axes[2].axvline(0.0, color="#1C1917", linestyle="--", linewidth=1.2)
    _style_ax(axes[2], "Phân phối Phần dư (Residuals)", "Giá trị phần dư", "Tần suất")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_train_test_forecasts(
    train: pd.Series,
    test: pd.Series,
    model_results: List[Dict[str, object]],
    out_path: Path,
) -> None:
    """Plot Train (80%), Test ground truth (20%), and multiple model forecasts."""
    fig, ax = plt.subplots(figsize=(13, 5.4), dpi=150)
    ax.plot(train.index[-60:], train.values[-60:], color="#78716C", linewidth=1.8, label="Train (60 tháng cuối)")
    ax.plot(test.index, test.values, color="#1C1917", linewidth=2.4, label="Test (Thực tế 20%)")

    palette = ["#0F4C5C", "#D95D39", "#16A34A", "#7C3AED"]
    styles = ["--", "-.", "-", ":"]
    for idx, res in enumerate(model_results):
        fc = res["forecast"]
        ax.plot(
            fc.index,
            fc.values,
            color=palette[idx % len(palette)],
            linestyle=styles[idx % len(styles)],
            linewidth=2.1,
            label=f"{res['model_name']} (RMSE={res['RMSE']}, MAPE={res['MAPE']}%)",
        )

    ax.axvline(test.index[0], color="#D95D39", linestyle=":", linewidth=1.5, label="Mốc chia Train/Test (80/20)")
    _style_ax(ax, "Bài 5: So sánh Dự báo ARIMA và SARIMA trên Tập Test (a10.csv)", "Thời gian (Tháng)", "Doanh số")
    ax.legend(loc="upper left", fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
