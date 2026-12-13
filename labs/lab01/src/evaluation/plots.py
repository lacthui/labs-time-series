"""L4 visualization helpers for Lab 1 (shared by pipeline and notebook)."""

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from src.models.autocorr import AutocorrResult
from src.models.decomposition import DecomposeResult

sns.set_theme(style="whitegrid")


def plot_series_overview(series: pd.Series, save_path: Path | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(series.index, series.values, color="#0284c7", linewidth=2.0, label="Passengers")
    ax.set_title("AirPassengers Monthly Series (1949 - 1960)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Passengers")
    ax.legend(loc="upper left")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_acf_pacf_pair(series: pd.Series, nlags: int = 40, save_path: Path | None = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(series.dropna(), lags=nlags, ax=axes[0], title=f"AirPassengers ACF (nlags={nlags})")
    plot_pacf(series.dropna(), lags=nlags, ax=axes[1], method="ywm", title=f"AirPassengers PACF (nlags={nlags})")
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
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(wn_series, lags=nlags, ax=axes[0], title=f"White Noise ACF (exceed={len(wn_res.significant_acf_lags)}/{nlags})")
    plot_acf(air_series, lags=nlags, ax=axes[1], title=f"AirPassengers ACF (exceed={len(air_res.significant_acf_lags)}/{nlags})")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_decomposition_result(res: DecomposeResult, save_path: Path | None = None) -> plt.Figure:
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    components = [
        ("Observed", res.observed, "#0f172a"),
        ("Trend", res.trend, "#0284c7"),
        ("Seasonal", res.seasonal, "#059669"),
        ("Residual", res.residual, "#d97706"),
    ]
    for ax, (label, comp, color) in zip(axes, components):
        ax.plot(comp.index, comp.values, color=color, linewidth=1.6)
        ax.set_ylabel(label)
    axes[0].set_title(f"{res.method.upper()} Decomposition ({res.model}, period={res.period})")
    axes[-1].set_xlabel("Date")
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
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)

    axes[0].plot(corrupted.index, corrupted.values, color="#64748b", linewidth=1.4, label="Corrupted (with NaNs)")
    outliers = corrupted[outlier_mask]
    axes[0].scatter(outliers.index, outliers.values, color="#dc2626", zorder=5, label=f"Detected Outliers ({len(outliers)})")
    axes[0].set_title("Before Imputation: Corrupted Series & Detected Outliers")
    axes[0].set_ylabel("Passengers")
    axes[0].legend(loc="upper left")

    axes[1].plot(ffill_series.index, ffill_series.values, color="#0284c7", linestyle="--", linewidth=1.5, label="Forward-Fill (ffill)")
    axes[1].plot(interp_series.index, interp_series.values, color="#059669", linewidth=1.6, alpha=0.85, label="Time Interpolation")
    axes[1].set_title("After Missing Imputation: Forward-Fill vs Interpolation")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Passengers")
    axes[1].legend(loc="upper left")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_rolling_statistics(rolling_df: pd.DataFrame, window: int = 12, save_path: Path | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(rolling_df.index, rolling_df["value"], color="#64748b", alpha=0.7, label="Observed")
    ax.plot(rolling_df.index, rolling_df["rolling_mean"], color="#0284c7", linewidth=2.0, label=f"Rolling Mean (w={window})")
    ax.plot(rolling_df.index, rolling_df["rolling_std"], color="#d97706", linewidth=1.8, label=f"Rolling Std (w={window})")
    ax.set_title(f"Rolling Mean and Standard Deviation (window={window})")
    ax.set_xlabel("Date")
    ax.set_ylabel("Passengers")
    ax.legend(loc="upper left")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_seasonal_monthly(series: pd.Series, save_path: Path | None = None) -> plt.Figure:
    df = pd.DataFrame({"value": series.values, "Year": series.index.year, "Month": series.index.month})
    fig, ax = plt.subplots(figsize=(10, 4.5))
    palette = sns.color_palette("viridis", n_colors=df["Year"].nunique())
    for (year, grp), color in zip(df.groupby("Year"), palette):
        ax.plot(grp["Month"], grp["value"], label=str(year), color=color, linewidth=1.5)
    ax.set_xticks(range(1, 13))
    ax.set_title("Seasonal Plot by Month (1949 - 1960)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Passengers")
    ax.legend(title="Year", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_seasonality_heatmap(series: pd.Series, save_path: Path | None = None) -> plt.Figure:
    df = pd.DataFrame({"value": series.values, "Year": series.index.year, "Month": series.index.month})
    pivot = df.pivot(index="Month", columns="Year", values="value")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(pivot, cmap="YlGnBu", annot=False, linewidths=0.4, ax=ax)
    ax.set_title("Seasonality Heatmap (Month x Year)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Month")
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
) -> Dict[str, str]:
    """Generate and save all 8 Lab 1 figures into `figures_dir`."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "overview": figures_dir / "01_airpassengers_overview.png",
        "acf_pacf": figures_dir / "02_acf_pacf_airpassengers.png",
        "white_noise_cmp": figures_dir / "03_white_noise_vs_airpassengers_acf.png",
        "decomp_stl": figures_dir / "04_decomposition_stl.png",
        "decomp_classical": figures_dir / "04b_decomposition_classical.png",
        "data_quality": figures_dir / "05_data_quality_missing_outliers.png",
        "rolling_stats": figures_dir / "06_rolling_mean_std.png",
        "seasonal_monthly": figures_dir / "07_seasonal_monthly_plot.png",
        "heatmap": figures_dir / "08_seasonality_heatmap.png",
    }

    plot_series_overview(air_series, save_path=paths["overview"])
    plot_acf_pacf_pair(air_series, nlags=nlags, save_path=paths["acf_pacf"])
    plot_white_noise_comparison(wn_series, air_series, wn_acf, air_acf, nlags=nlags, save_path=paths["white_noise_cmp"])
    plot_decomposition_result(stl_res, save_path=paths["decomp_stl"])
    plot_decomposition_result(cls_res, save_path=paths["decomp_classical"])
    plot_data_quality_before_after(corrupted, ffill_series, interp_series, outlier_mask, save_path=paths["data_quality"])
    plot_rolling_statistics(rolling_df, window=rolling_window, save_path=paths["rolling_stats"])
    plot_seasonal_monthly(air_series, save_path=paths["seasonal_monthly"])
    plot_seasonality_heatmap(air_series, save_path=paths["heatmap"])

    return {k: str(v.name) for k, v in paths.items()}
