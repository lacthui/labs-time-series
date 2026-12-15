"""L4 visualization helpers for Lab 1 (shared by pipeline and notebook)."""

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from src.models.autocorr import AutocorrResult
from src.models.decomposition import DecomposeResult

sns.set_theme(style="whitegrid")


def _add_autocorr_legend(ax: plt.Axes, series_label: str) -> None:
    """Attach explicit legend for statsmodels ACF/PACF plots."""
    handles = [
        Line2D([0], [0], color="#1f77b4", marker="o", linestyle="-", linewidth=1.6, label=series_label),
        Patch(facecolor="#1f77b4", alpha=0.25, label="Dải tin cậy 95% (White Noise)"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=9, frameon=True)


def plot_dataset_distribution(series: pd.Series, save_path: Path | None = None) -> plt.Figure:
    """Visualize distribution and descriptive summary (Histogram + KDE + Boxplot)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    mean_val = float(series.mean())
    median_val = float(series.median())

    sns.histplot(x=series.values, bins=15, kde=True, color="#0284c7", ax=axes[0], label="Tần suất & Đường mật độ KDE")
    axes[0].axvline(mean_val, color="#dc2626", linestyle="--", linewidth=1.8, label=f"Mean = {mean_val:.1f}")
    axes[0].axvline(median_val, color="#059669", linestyle="-.", linewidth=1.8, label=f"Median = {median_val:.1f}")
    axes[0].set_title("Phân phối Giá trị AirPassengers (Histogram + KDE)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Số hành khách")
    axes[0].set_ylabel("Số lượng tháng (tổng 15 cột = 144 tháng)")
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].legend(loc="upper right", frameon=True)

    sns.boxplot(x=series.values, color="#38bdf8", ax=axes[1])
    axes[1].scatter([mean_val], [0], color="#dc2626", zorder=5, s=60, label=f"Mean = {mean_val:.1f}")
    axes[1].set_title("Biểu đồ Hộp (Boxplot: Min, Q1, Median, Q3, Max)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Số hành khách")
    axes[1].legend(loc="upper right", frameon=True)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_series_overview(series: pd.Series, save_path: Path | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(series.index, series.values, color="#0284c7", linewidth=2.2, label="Số hành khách theo tháng (AirPassengers)")
    ax.set_title("Biểu đồ Chuỗi Thời Gian AirPassengers (1949 - 1960)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Thời gian (Tháng)")
    ax.set_ylabel("Số hành khách")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_acf_pacf_pair(series: pd.Series, nlags: int = 40, save_path: Path | None = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    plot_acf(series.dropna(), lags=nlags, bartlett_confint=False, ax=axes[0], title=f"Hàm Tự Tương Quan ACF (nlags={nlags})")
    axes[0].set_xlabel("Độ trễ (Lag)")
    axes[0].set_ylabel("Hệ số ACF")
    _add_autocorr_legend(axes[0], "Giá trị ACF")

    plot_pacf(series.dropna(), lags=nlags, ax=axes[1], method="ywm", title=f"Hàm Tự Tương Quan Riêng Phần PACF (nlags={nlags})")
    axes[1].set_xlabel("Độ trễ (Lag)")
    axes[1].set_ylabel("Hệ số PACF")
    _add_autocorr_legend(axes[1], "Giá trị PACF")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_lag_scatter(series: pd.Series, lags: tuple = (1, 12), save_path: Path | None = None) -> plt.Figure:
    """Plot y_t vs y_{t-k} scatter plots with linear fit and Pearson correlation."""
    fig, axes = plt.subplots(1, len(lags), figsize=(13, 5))
    if len(lags) == 1:
        axes = [axes]
    clean = series.dropna().astype(float)
    for ax, lag in zip(axes, lags):
        x = clean.shift(lag).dropna()
        y = clean.loc[x.index]
        corr = float(x.corr(y))
        sns.regplot(
            x=x.values,
            y=y.values,
            ax=ax,
            scatter_kws={"alpha": 0.65, "color": "#0284c7", "s": 35, "label": f"Quan sát (y_t, y_t-{lag})"},
            line_kws={"color": "#dc2626", "linewidth": 2.0, "label": f"Đường xu hướng tuyến tính (r = {corr:.3f})"},
        )
        ax.set_title(f"Lag Plot: y(t) vs y(t - {lag}) | r = {corr:.3f}", fontsize=12, fontweight="bold")
        ax.set_xlabel(f"Số hành khách tại t - {lag}")
        ax.set_ylabel("Số hành khách tại t")
        ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_residual_acf_comparison(
    stl_res: DecomposeResult,
    cls_res: DecomposeResult,
    nlags: int = 24,
    save_path: Path | None = None,
) -> plt.Figure:
    """Compare residual ACF between STL and Classical Multiplicative decomposition."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    stl_resid = stl_res.residual.dropna()
    cls_resid = cls_res.residual.dropna()

    plot_acf(
        stl_resid,
        lags=nlags,
        bartlett_confint=False,
        ax=axes[0],
        title=f"ACF Phần Dư STL (vượt ngưỡng={stl_res.residual_acf_exceed_ratio * 100:.1f}%)",
    )
    axes[0].set_xlabel("Độ trễ (Lag)")
    axes[0].set_ylabel("Hệ số ACF")
    _add_autocorr_legend(axes[0], "ACF Residual STL")

    plot_acf(
        cls_resid,
        lags=nlags,
        bartlett_confint=False,
        ax=axes[1],
        title=f"ACF Phần Dư Classical Multiplicative (vượt ngưỡng={cls_res.residual_acf_exceed_ratio * 100:.1f}%)",
    )
    axes[1].set_xlabel("Độ trễ (Lag)")
    axes[1].set_ylabel("Hệ số ACF")
    _add_autocorr_legend(axes[1], "ACF Residual Classical")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_white_noise_series(wn_series: pd.Series, save_path: Path | None = None) -> plt.Figure:
    """Plot the generated 1000-point synthetic White Noise series."""
    fig, ax = plt.subplots(figsize=(13, 4.5))
    mean_val = float(wn_series.mean())
    std_val = float(wn_series.std(ddof=1))
    ax.plot(wn_series.index, wn_series.values, color="#475569", linewidth=0.9, alpha=0.85, label="White Noise N(0, 1) (1000 điểm)")
    ax.axhline(mean_val, color="#dc2626", linestyle="--", linewidth=1.6, label=f"Trung bình mẫu = {mean_val:.4f}")
    ax.axhline(2 * std_val, color="#0284c7", linestyle=":", linewidth=1.3, label=f"Ngưỡng +/-2 Std (+/-{2 * std_val:.2f})")
    ax.axhline(-2 * std_val, color="#0284c7", linestyle=":", linewidth=1.3)
    ax.set_title("Chuỗi White Noise Tổng Hợp bằng NumPy (N = 1000 điểm, seed = 42)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Bước thời gian (Step)")
    ax.set_ylabel("Giá trị")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_white_noise_comparison(
    wn_series: pd.Series,
    air_series: pd.Series,
    wn_res: AutocorrResult,
    air_res: AutocorrResult,
    nlags: int = 40,
    save_path: Path | None = None,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    plot_acf(
        wn_series,
        lags=nlags,
        bartlett_confint=False,
        ax=axes[0],
        title=f"White Noise N(0,1) ACF (vượt ngưỡng={len(wn_res.significant_acf_lags)}/{nlags})",
    )
    axes[0].set_xlabel("Độ trễ (Lag)")
    axes[0].set_ylabel("Hệ số ACF")
    _add_autocorr_legend(axes[0], "ACF White Noise")

    plot_acf(
        air_series,
        lags=nlags,
        bartlett_confint=False,
        ax=axes[1],
        title=f"AirPassengers ACF (vượt ngưỡng={len(air_res.significant_acf_lags)}/{nlags})",
    )
    axes[1].set_xlabel("Độ trễ (Lag)")
    axes[1].set_ylabel("Hệ số ACF")
    _add_autocorr_legend(axes[1], "ACF AirPassengers")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_decomposition_result(res: DecomposeResult, save_path: Path | None = None) -> plt.Figure:
    fig, axes = plt.subplots(4, 1, figsize=(14, 11.5), sharex=True)
    components = [
        ("Observed (Chuỗi gốc)", res.observed, "#0f172a"),
        ("Trend (Xu hướng)", res.trend, "#0284c7"),
        ("Seasonal (Mùa vụ)", res.seasonal, "#059669"),
        ("Residual (Phần dư)", res.residual, "#d97706"),
    ]
    for ax, (label, comp, color) in zip(axes, components):
        ax.plot(comp.index, comp.values, color=color, linewidth=2.0, label=label)
        ax.set_ylabel(label.split(" ")[0], fontsize=11)
        ax.legend(loc="upper left", fontsize=10, frameon=True)
    axes[0].set_title(f"Phân rã {res.method.upper()} ({res.model}, chu kỳ={res.period} tháng)", fontsize=14, fontweight="bold")
    axes[-1].set_xlabel("Thời gian", fontsize=11)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=160)
        plt.close(fig)
    return fig


def plot_missing_injected(
    corrupted: pd.Series,
    save_path: Path | None = None,
) -> plt.Figure:
    """Visualize series with injected NaN gaps and missing count."""
    fig, ax = plt.subplots(figsize=(13, 4.8))
    nan_idx = corrupted.index[corrupted.isna()]
    ax.plot(corrupted.index, corrupted.values, color="#475569", linewidth=1.8, marker="o", markersize=2.5, label="Chuỗi bị chèn NaN")
    for i, ts in enumerate(nan_idx):
        ax.axvline(ts, color="#ef4444", linestyle=":", linewidth=1.4, alpha=0.8, label=f"Vị trí thiếu NaN (isna().sum() = {len(nan_idx)})" if i == 0 else None)
    ax.set_title(f"Bài 4.1 & 4.2: Dữ liệu thiếu (NaN) giả lập — isna().sum() = {len(nan_idx)}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Thời gian")
    ax.set_ylabel("Số hành khách")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_imputation_comparison(
    corrupted: pd.Series,
    ffill_series: pd.Series,
    interp_series: pd.Series,
    save_path: Path | None = None,
) -> plt.Figure:
    """Compare Forward-Fill and Interpolation on missing positions."""
    fig, ax = plt.subplots(figsize=(13, 5))
    nan_mask = corrupted.isna()
    ax.plot(ffill_series.index, ffill_series.values, color="#0284c7", linestyle="--", linewidth=1.8, label="Forward-Fill (ffill) -> isna=0")
    ax.plot(interp_series.index, interp_series.values, color="#059669", linewidth=1.8, alpha=0.85, label="Interpolation (nội suy) -> isna=0")
    ax.scatter(ffill_series.index[nan_mask], ffill_series[nan_mask], color="#0284c7", marker="s", s=50, zorder=5, label="Điểm điền bởi ffill")
    ax.scatter(interp_series.index[nan_mask], interp_series[nan_mask], color="#059669", marker="^", s=55, zorder=6, label="Điểm điền bởi Interpolation")
    ax.set_title("Bài 4.4: Xử lý Missing (SAU khi phát hiện outlier) — Forward-Fill vs Interpolation", fontsize=13, fontweight="bold")
    ax.set_xlabel("Thời gian")
    ax.set_ylabel("Số hành khách")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_outlier_detection_iqr(
    corrupted: pd.Series,
    iqr_mask: pd.Series,
    multiplier: float = 1.5,
    save_path: Path | None = None,
) -> plt.Figure:
    """Visualize outlier detection using IQR only (before missing imputation)."""
    clean = corrupted.dropna()
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    upper = q3 + multiplier * iqr
    lower = q1 - multiplier * iqr

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(corrupted.index, corrupted.values, color="#64748b", linewidth=1.6, label="Chuỗi gốc có lỗi (trước xử lý missing)")
    ax.axhline(upper, color="#f59e0b", linestyle="--", linewidth=1.8, label=f"Ngưỡng trên IQR ({upper:.1f})")
    ax.axhline(lower, color="#0284c7", linestyle=":", linewidth=1.4, label=f"Ngưỡng dưới IQR ({lower:.1f})")
    outliers = corrupted[iqr_mask]
    ax.scatter(outliers.index, outliers.values, color="#dc2626", s=85, zorder=5, label=f"Outliers phát hiện bởi IQR ({len(outliers)} điểm)")
    ax.set_title(f"Bài 4.3: Phát hiện Outliers bằng IQR ({multiplier}x) TRƯỚC khi xử lý Missing", fontsize=13, fontweight="bold")
    ax.set_xlabel("Thời gian")
    ax.set_ylabel("Số hành khách")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_data_quality_before_after(
    corrupted: pd.Series,
    ffill_series: pd.Series,
    interp_series: pd.Series,
    outlier_mask: pd.Series,
    save_path: Path | None = None,
) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)

    axes[0].plot(corrupted.index, corrupted.values, color="#64748b", linewidth=1.6, label="Chuỗi bị lỗi (có 8 NaN)")
    outliers = corrupted[outlier_mask]
    axes[0].scatter(outliers.index, outliers.values, color="#dc2626", s=55, zorder=5, label=f"Outliers phát hiện ({len(outliers)} điểm)")
    axes[0].set_title("Trước khi xử lý: Chuỗi có 8 NaN (đứt gãy) và 3 Outliers (chấm đỏ > 850)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Số hành khách")
    axes[0].legend(loc="upper left", frameon=True)

    axes[1].plot(ffill_series.index, ffill_series.values, color="#0284c7", linestyle="--", linewidth=1.8, label="Sau xử lý (Loại Outlier + Forward-Fill)")
    axes[1].plot(interp_series.index, interp_series.values, color="#059669", linewidth=1.8, alpha=0.85, label="Sau xử lý (Loại Outlier + Time Interpolation)")
    axes[1].set_title("Sau khi xử lý: Đã loại bỏ 3 Outliers và điền sạch toàn bộ NaN (0 lỗi)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Thời gian")
    axes[1].set_ylabel("Số hành khách")
    axes[1].legend(loc="upper left", frameon=True)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_rolling_statistics(rolling_df: pd.DataFrame, window: int = 12, save_path: Path | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(rolling_df.index, rolling_df["value"], color="#64748b", alpha=0.75, linewidth=1.5, label="Chuỗi gốc (Observed)")
    ax.plot(rolling_df.index, rolling_df["rolling_mean"], color="#0284c7", linewidth=2.2, label=f"Trung bình trượt (Rolling Mean, w={window})")
    ax.plot(rolling_df.index, rolling_df["rolling_std"], color="#d97706", linewidth=2.0, label=f"Độ lệch chuẩn trượt (Rolling Std, w={window})")
    ax.set_title(f"Thống kê trượt Rolling Mean & Rolling Std (cửa sổ={window} tháng)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Thời gian")
    ax.set_ylabel("Số hành khách")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_seasonal_monthly(series: pd.Series, save_path: Path | None = None) -> plt.Figure:
    df = pd.DataFrame({"value": series.values, "Year": series.index.year, "Month": series.index.month})
    fig, ax = plt.subplots(figsize=(12, 5.2))
    palette = sns.color_palette("viridis", n_colors=df["Year"].nunique())
    for (year, grp), color in zip(df.groupby("Year"), palette):
        ax.plot(grp["Month"], grp["value"], marker="o", markersize=3.5, label=str(year), color=color, linewidth=1.7)
    ax.set_xticks(range(1, 13))
    ax.set_title("Biểu đồ Mùa Vụ Theo Tháng (Seasonal Plot 1949 - 1960)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Tháng trong năm")
    ax.set_ylabel("Số hành khách")
    ax.legend(title="Năm", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9, frameon=True)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_seasonality_heatmap(series: pd.Series, save_path: Path | None = None) -> plt.Figure:
    df = pd.DataFrame({"value": series.values, "Year": series.index.year, "Month": series.index.month})
    pivot = df.pivot(index="Month", columns="Year", values="value")
    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.heatmap(
        pivot,
        cmap="YlGnBu",
        annot=True,
        fmt=".0f",
        annot_kws={"size": 8},
        linewidths=0.5,
        cbar_kws={"label": "Số hành khách (Passengers)"},
        ax=ax,
    )
    ax.set_title("Heatmap Mùa Vụ (Tháng x Năm)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Năm")
    ax.set_ylabel("Tháng")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def generate_all_figures(
    figures_dir: Path,
    air_series: pd.Series,
    wn_series: pd.Series,
    air_acf: AutocorrResult,
    wn_acf: AutocorrResult,
    stl_res: DecomposeResult,
    cls_res: DecomposeResult,
    corrupted: pd.Series,
    ffill_series: pd.Series,
    interp_series: pd.Series,
    outlier_mask: pd.Series,
    rolling_df: pd.DataFrame,
    nlags: int,
    rolling_window: int,
    iqr_multiplier: float = 1.5,
) -> Dict[str, str]:
    """Generate and save all Lab 1 figures into `figures_dir`."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "dist_summary": figures_dir / "00_dataset_distribution_summary.png",
        "overview": figures_dir / "01_airpassengers_overview.png",
        "acf_pacf": figures_dir / "02_acf_pacf_airpassengers.png",
        "lag_scatter": figures_dir / "02b_lag_scatter_plot.png",
        "white_noise_series": figures_dir / "03a_white_noise_series.png",
        "white_noise_cmp": figures_dir / "03_white_noise_vs_airpassengers_acf.png",
        "decomp_stl": figures_dir / "04_decomposition_stl.png",
        "decomp_classical": figures_dir / "04b_decomposition_classical.png",
        "residual_acf_cmp": figures_dir / "04c_residual_acf_comparison.png",
        "missing_injected": figures_dir / "05a_missing_injected_check.png",
        "imputation_cmp": figures_dir / "05b_missing_imputation_compare.png",
        "outlier_methods": figures_dir / "05c_outlier_detection_methods.png",
        "data_quality": figures_dir / "05_data_quality_missing_outliers.png",
        "rolling_stats": figures_dir / "06_rolling_mean_std.png",
        "seasonal_monthly": figures_dir / "07_seasonal_monthly_plot.png",
        "heatmap": figures_dir / "08_seasonality_heatmap.png",
    }

    plot_dataset_distribution(air_series, save_path=paths["dist_summary"])
    plot_series_overview(air_series, save_path=paths["overview"])
    plot_acf_pacf_pair(air_series, nlags=nlags, save_path=paths["acf_pacf"])
    plot_lag_scatter(air_series, lags=(1, 12), save_path=paths["lag_scatter"])
    plot_white_noise_series(wn_series, save_path=paths["white_noise_series"])
    plot_white_noise_comparison(wn_series, air_series, wn_acf, air_acf, nlags=nlags, save_path=paths["white_noise_cmp"])
    plot_decomposition_result(stl_res, save_path=paths["decomp_stl"])
    plot_decomposition_result(cls_res, save_path=paths["decomp_classical"])
    plot_residual_acf_comparison(stl_res, cls_res, nlags=min(24, nlags), save_path=paths["residual_acf_cmp"])
    plot_missing_injected(corrupted, save_path=paths["missing_injected"])
    plot_imputation_comparison(corrupted, ffill_series, interp_series, save_path=paths["imputation_cmp"])
    plot_outlier_detection_iqr(corrupted, outlier_mask, multiplier=iqr_multiplier, save_path=paths["outlier_methods"])
    plot_data_quality_before_after(corrupted, ffill_series, interp_series, outlier_mask, save_path=paths["data_quality"])
    plot_rolling_statistics(rolling_df, window=rolling_window, save_path=paths["rolling_stats"])
    plot_seasonal_monthly(air_series, save_path=paths["seasonal_monthly"])
    plot_seasonality_heatmap(air_series, save_path=paths["heatmap"])

    return {k: str(v.name) for k, v in paths.items()}
