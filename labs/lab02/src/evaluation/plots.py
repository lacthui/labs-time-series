"""Vietnamese visualization helpers for Lab 2 (ADF, differencing, ACF/PACF, residuals, forecast)."""

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.stationarity import format_kpss_pvalue

plt.rcParams["axes.unicode_minus"] = False


def plot_raw_series(train: pd.Series, title: str, out_path: Path, ylabel: str) -> None:
    """Plot the original training series for a focused EDA view."""
    fig, ax = plt.subplots(figsize=(12, 4), dpi=150)
    ax.plot(train.index, train.values, color="#0F4C5C")
    _style_ax(ax, title, "Thời gian", ylabel)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_training_eda(train: pd.Series, dataset: str, out_path: Path, period: int = 12) -> None:
    """Show training-only trend, distribution, monthly seasonality and calendar heatmap."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=150)
    rolling = train.rolling(period)
    mean, std = rolling.mean(), rolling.std()
    axes[0, 0].plot(train.index, train.values, label="Train", color="#0F4C5C")
    axes[0, 0].plot(mean.index, mean.values, label=f"Mean {period} tháng", color="#D95D39")
    axes[0, 0].fill_between(mean.index, (mean - std).to_numpy(), (mean + std).to_numpy(), alpha=0.15)
    _style_ax(axes[0, 0], "Chuỗi và thống kê trượt", "Thời gian", "Giá trị")
    axes[0, 0].legend()
    axes[0, 1].hist(train.values, bins=16, color="#0F4C5C", edgecolor="white")
    axes[0, 1].axvline(train.median(), color="#D95D39", linestyle="--", label="Trung vị")
    _style_ax(axes[0, 1], "Phân phối Train", "Giá trị", "Số quan sát")
    axes[0, 1].legend()
    groups = [train[train.index.month == month].values for month in range(1, 13)]
    axes[1, 0].boxplot(groups, tick_labels=[str(m) for m in range(1, 13)])
    _style_ax(axes[1, 0], "Phân phối theo tháng", "Tháng", "Giá trị")
    calendar = pd.DataFrame({"year": train.index.year, "month": train.index.month, "value": train.values})
    heat = calendar.pivot(index="month", columns="year", values="value")
    image = axes[1, 1].imshow(heat.to_numpy(), aspect="auto", cmap="YlGnBu")
    axes[1, 1].set_xticks(range(len(heat.columns)), [str(y) for y in heat.columns], rotation=60, fontsize=7)
    axes[1, 1].set_yticks(range(len(heat.index)), [str(m) for m in heat.index])
    _style_ax(axes[1, 1], "Tháng theo năm", "Năm", "Tháng")
    fig.colorbar(image, ax=axes[1, 1])
    fig.suptitle(f"EDA trên Train — {dataset}", fontsize=16)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_training_transformations(analysis: Dict, dataset: str, out_path: Path) -> None:
    """Plot transformations with their measured stationarity test p-values."""
    fig, axes = plt.subplots(4, 2, figsize=(14, 12), dpi=150)
    stats = {row["name"]: row for row in analysis["summary"]["transformations"]}
    for ax, (name, values) in zip(axes.flat, analysis["series"].items()):
        ax.plot(values.index, values.values, color="#0F4C5C", linewidth=1.2)
        row = stats[name]
        _style_ax(ax, f"{name} | ADF p={row['p_value']:.3g} | KPSS p{format_kpss_pvalue(row['kpss_pvalue'])}", "Thời gian", "Giá trị")
    fig.suptitle(f"Các phép biến đổi trên Train — {dataset}", fontsize=16)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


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
    compact: bool = False,
) -> None:
    """Plot ACF/PACF stems: flat White Noise band and Bartlett funnel band for ACF."""
    acf_vals = acf_pacf_info["acf"]
    pacf_vals = acf_pacf_info["pacf"]
    bound = float(acf_pacf_info["conf_bound"])
    bartlett_lower = acf_pacf_info.get("bartlett_lower")
    bartlett_upper = acf_pacf_info.get("bartlett_upper")
    lags = np.arange(len(acf_vals))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=150)
    titles = ("ACF", "PACF") if compact else (
        f"{title_prefix}: Hàm Tự tương quan (ACF)",
        f"{title_prefix}: Hàm Tự tương quan Riêng phần (PACF)",
    )
    for ax, vals, name in [
        (axes[0], acf_vals, titles[0]),
        (axes[1], pacf_vals, titles[1]),
    ]:
        ax.stem(lags, vals, linefmt="#0F4C5C", markerfmt="o", basefmt=" ")
        ax.axhline(0.0, color="#1C1917", linewidth=1.0)
        ax.axhspan(-bound, bound, color="#0F4C5C", alpha=0.14, label=f"Dải phẳng White Noise 95% (+/-{bound})")
        if ax is axes[0] and bartlett_lower is not None and bartlett_upper is not None:
            bl = np.asarray(bartlett_lower, dtype="float64")
            bu = np.asarray(bartlett_upper, dtype="float64")
            ax.fill_between(lags, bl, bu, color="#D95D39", alpha=0.10, label="Dải Bartlett 95% (dải phễu)")
            ax.plot(lags, bu, color="#D95D39", linestyle="--", linewidth=1.1)
            ax.plot(lags, bl, color="#D95D39", linestyle="--", linewidth=1.1)
        _style_ax(ax, name, "Độ trễ (Lag)", "Hệ số tương quan")
        ax.set_ylim(-1.05, 1.05)
        ax.legend(loc="upper right", fontsize=8)

    if compact:
        fig.suptitle(title_prefix, fontsize=16, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
    else:
        plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_residual_diagnostics(
    model_res: Dict[str, object],
    out_path: Path,
) -> None:
    """Plot residual series over time, residual ACF, histogram, and Q-Q plot (docs/time_series.md)."""
    from scipy import stats

    diag = model_res["diagnostics"]
    resid = pd.Series(model_res["residuals"]).dropna().iloc[int(diag["burn_in"]):]
    acf_vals = diag["resid_acf"]
    bound = float(diag["resid_conf_bound"])
    lags = np.arange(len(acf_vals))

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.0), dpi=150)

    axes[0, 0].plot(resid.index, resid.values, color="#0F4C5C", linewidth=1.3)
    axes[0, 0].axhline(0.0, color="#D95D39", linestyle="--", linewidth=1.2)
    _style_ax(
        axes[0, 0],
        f"Phần dư {model_res['model_name']} (Mean={diag['resid_mean']})",
        "Thời gian",
        "Residual",
    )

    axes[0, 1].stem(lags, acf_vals, linefmt="#0F4C5C", markerfmt="o", basefmt=" ")
    axes[0, 1].axhline(0.0, color="#1C1917", linewidth=1.0)
    axes[0, 1].axhspan(-bound, bound, color="#0F4C5C", alpha=0.14, label=f"+/-{bound}")
    _style_ax(
        axes[0, 1],
        f"ACF Phần dư (Ljung-Box p={diag.get('lb_lag_10_pval', 'N/A')})",
        "Lag",
        "ACF",
    )
    axes[0, 1].set_ylim(-1.05, 1.05)
    axes[0, 1].legend(loc="upper right", fontsize=9)

    axes[1, 0].hist(resid.values, bins=18, color="#D95D39", alpha=0.75, edgecolor="white")
    axes[1, 0].axvline(0.0, color="#1C1917", linestyle="--", linewidth=1.2)
    _style_ax(axes[1, 0], "Phân phối Phần dư (Histogram)", "Giá trị phần dư", "Tần suất")

    (osm, osr), (slope, intercept, r_val) = stats.probplot(resid.values, dist="norm")
    axes[1, 1].scatter(osm, osr, color="#0F4C5C", alpha=0.7, s=28, edgecolors="white")
    axes[1, 1].plot(osm, slope * np.asarray(osm) + intercept, color="#D95D39", linestyle="--", linewidth=1.6, label=f"Đường chuẩn (R={r_val:.3f})")
    _style_ax(
        axes[1, 1],
        "Q-Q Plot Phần dư (scipy.stats.probplot)",
        "Phân vị Chuẩn Lý thuyết",
        "Phân vị Phần dư Thực tế",
    )
    axes[1, 1].legend(loc="upper left", fontsize=9)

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
    _style_ax(ax, "So sánh dự báo ARIMA và SARIMA trên tập Test", "Thời gian (Tháng)", "Giá trị")
    ax.legend(loc="upper left", fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_validation_ranking(validation: Dict[str, object], dataset: str, out_path: Path) -> None:
    """Plot mean validation RMSE for candidates that converged in every fold."""
    ranking = [row for row in validation["ranking"] if row["eligible"]]
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    names = [row["name"] for row in ranking]
    values = [row["mean_RMSE"] for row in ranking]
    ax.barh(names, values, color="#0F4C5C")
    ax.invert_yaxis()
    _style_ax(ax, f"Validation theo thời gian · {dataset}", "RMSE trung bình", "Ứng viên")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_distribution_and_boxplot(train: pd.Series, out_path: Path) -> None:
    """Plot histogram+KDE and boxplot on Train split for EDA (docs/eda.md)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    vals = train.dropna().to_numpy()
    mean_v, med_v = float(np.mean(vals)), float(np.median(vals))

    axes[0].hist(vals, bins=16, density=True, color="#0F4C5C", alpha=0.65, edgecolor="white", label="Histogram")
    train.plot.kde(ax=axes[0], color="#D95D39", linewidth=2.2, label="KDE")
    axes[0].axvline(mean_v, color="#1C1917", linestyle="--", linewidth=1.4, label=f"Mean = {mean_v:.2f}")
    axes[0].axvline(med_v, color="#16A34A", linestyle=":", linewidth=1.8, label=f"Median = {med_v:.2f}")
    _style_ax(axes[0], "EDA (docs/eda.md): Phân phối Doanh số (Train)", "Doanh số", "Mật độ")
    axes[0].legend(fontsize=9)

    axes[1].boxplot(vals, vert=False, patch_artist=True, boxprops=dict(facecolor="#0F4C5C", alpha=0.5))
    _style_ax(axes[1], "EDA: Boxplot Phát hiện Outlier (Train)", "Doanh số", "")
    axes[1].set_yticks([])

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_seasonal_and_heatmap(series: pd.Series, out_path: Path) -> None:
    """Plot monthly seasonal lines and year-by-month heatmap."""
    df_tmp = pd.DataFrame({"value": series.values, "year": series.index.year, "month": series.index.month})
    pivot = df_tmp.pivot(index="month", columns="year", values="value")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=150)
    for col in pivot.columns:
        axes[0].plot(pivot.index, pivot[col], marker="o", markersize=3, linewidth=1.3, alpha=0.8, label=str(col))
    _style_ax(axes[0], "EDA: Biểu đồ Mùa vụ theo Tháng (Seasonal Plot)", "Tháng", "Doanh số")
    axes[0].set_xticks(range(1, 13))

    im = axes[1].imshow(pivot.to_numpy(), aspect="auto", cmap="YlGnBu")
    _style_ax(axes[1], "EDA: Heatmap Mùa vụ (Tháng x Năm)", "Năm", "Tháng")
    axes[1].set_xticks(range(len(pivot.columns)))
    axes[1].set_xticklabels([str(c)[2:] for c in pivot.columns], fontsize=8)
    axes[1].set_yticks(range(12))
    axes[1].set_yticklabels(range(1, 13))
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_stl_decomposition(train: pd.Series, out_path: Path) -> None:
    """Plot STL decomposition (Observed, Trend, Seasonal, Residual) on Train."""
    from statsmodels.tsa.seasonal import STL

    res = STL(train, period=12, robust=True).fit()
    fig, axes = plt.subplots(4, 1, figsize=(13, 8.2), dpi=150, sharex=True)
    parts = [
        (res.observed, "Observed (Chuỗi gốc Train)", "#0F4C5C"),
        (res.trend, "Trend (Xu hướng tăng dài hạn)", "#D95D39"),
        (res.seasonal, "Seasonal (Mùa vụ 12 tháng)", "#16A34A"),
        (res.resid, "Residual (Phần dư)", "#78716C"),
    ]
    for ax, (data, title, color) in zip(axes, parts):
        ax.plot(data.index, data.values, color=color, linewidth=1.5)
        ax.set_ylabel(title.split(" ")[0], fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[-1].set_xlabel("Thời gian", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_stl_vs_classical(comparison: Dict[str, object], out_path: Path) -> None:
    """Plot STL vs Classical multiplicative decomposition on Train."""
    series = comparison["series"]
    stl_stats = comparison["stl"]
    cl_stats = comparison["classical_multiplicative"]
    stl_seas = pd.Series(series["stl_seasonal"])
    cl_seas = pd.Series(series["classical_seasonal"])
    stl_res = pd.Series(series["stl_resid"])
    cl_res = pd.Series(series["classical_mul_resid"])

    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), dpi=150)
    axes[0].plot(stl_seas.index, stl_seas.values, color="#0F4C5C", linewidth=1.5, label="STL Seasonal (robust=True)")
    right = axes[0].twinx()
    right.plot(cl_seas.index, cl_seas.values, color="#D95D39", linewidth=1.2, linestyle="--", label="Classical Multiplicative")
    _style_ax(axes[0], "Thành phần mùa vụ trên hai thang đo", "Thời gian", "STL, đơn vị gốc")
    right.set_ylabel("Hệ số nhân")
    handles, labels = axes[0].get_legend_handles_labels()
    right_handles, right_labels = right.get_legend_handles_labels()
    axes[0].legend(handles + right_handles, labels + right_labels, loc="upper left", fontsize=9)

    axes[1].plot(stl_res.index, stl_res.values, color="#0F4C5C", linewidth=1.3, label=f"STL Residual (Std={stl_stats['resid_std']}, ACF12={stl_stats['resid_acf12']})")
    axes[1].plot(cl_res.index, cl_res.values, color="#D95D39", linewidth=1.1, alpha=0.85, label=f"Classical Multiplicative Residual (Std={cl_stats['resid_std']}, ACF12={cl_stats['resid_acf12']})")
    axes[1].axhline(0.0, color="#1C1917", linestyle="--", linewidth=1.0)
    _style_ax(axes[1], "So sánh phần dư trên đơn vị gốc", "Thời gian", "Phần dư")
    axes[1].legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_seasonal_diff_comparison(
    diff1: pd.Series,
    diff_seas: pd.Series,
    adf_diff1: Dict[str, object],
    adf_seas: Dict[str, object],
    out_path: Path,
) -> None:
    """Compare regular differencing (d=1) vs seasonal differencing (d=1, D=1, s=12)."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.2), dpi=150)
    axes[0].plot(diff1.index, diff1.values, color="#D95D39", linewidth=1.5)
    axes[0].axhline(0.0, color="#1C1917", linestyle="--", linewidth=1.0)
    _style_ax(
        axes[0],
        f"Sai phân bậc 1 d=1 (ADF = {adf_diff1['adf_stat']}, p = {adf_diff1['p_value_rounded']} -> Còn mùa vụ s=12)",
        "Thời gian",
        "Diff(1)",
    )

    axes[1].plot(diff_seas.index, diff_seas.values, color="#16A34A", linewidth=1.5)
    axes[1].axhline(0.0, color="#1C1917", linestyle="--", linewidth=1.0)
    _style_ax(
        axes[1],
        f"Sai phân d=1, D=1, s=12 (ADF = {adf_seas['adf_stat']}, p = {adf_seas['p_value_rounded']} -> Đạt dừng mạnh)",
        "Thời gian",
        "Diff(1) + Seasonal(12)",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_model_metrics_comparison(model_rows: List[Dict[str, object]], out_path: Path) -> None:
    """Compare forecast errors on the same holdout and original scale."""
    names = [str(m["model_name"]) for m in model_rows]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), dpi=150)
    for ax, metric, color in zip(axes, ("MAE", "RMSE", "MAPE"), ("#16A34A", "#0F4C5C", "#D95D39")):
        ax.bar(x, [float(row[metric]) for row in model_rows], color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
        _style_ax(ax, f"{metric} trên Test", "Mô hình", "Phần trăm" if metric == "MAPE" else "Sai số")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_lag_scatter(train: pd.Series, out_path: Path) -> None:
    """Plot Lag-1 and Lag-12 scatter plots (docs/time_series.md Step 3)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=150)
    for ax, lag, title in [
        (axes[0], 1, "Lag-1 Scatter: y(t) vs y(t-1)"),
        (axes[1], 12, "Lag-12 Scatter: y(t) vs y(t-12) (Mùa vụ năm)"),
    ]:
        x = train.shift(lag).dropna()
        y = train.loc[x.index]
        ax.scatter(x.values, y.values, color="#0F4C5C", alpha=0.65, edgecolors="white", s=40)
        lims = [min(x.min(), y.min()), max(x.max(), y.max())]
        ax.plot(lims, lims, color="#D95D39", linestyle="--", linewidth=1.4, label="Đường y = x")
        _style_ax(ax, f"EDA (docs/time_series.md): {title}", f"y(t-{lag})", "y(t)")
        ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_log_variance_stabilization(
    train: pd.Series,
    log_train: pd.Series,
    log_diff1: pd.Series,
    adf_log_diff1: Dict[str, object],
    out_path: Path,
) -> None:
    """Plot log transform variance stabilization + diff(log) (docs/feature.md Step 4)."""
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.5), dpi=150)
    axes[0].plot(train.index, train.values, color="#0F4C5C", linewidth=1.6)
    _style_ax(axes[0], "Chuỗi gốc (Biên độ mùa vụ phình to theo thời gian)", "Thời gian", "Doanh số")

    axes[1].plot(log_train.index, log_train.values, color="#7C3AED", linewidth=1.6)
    _style_ax(axes[1], "Bước 4 (docs/feature.md): Sau Log Transform ln(y) -> Ổn định phương sai", "Thời gian", "ln(y)")

    axes[2].plot(log_diff1.index, log_diff1.values, color="#16A34A", linewidth=1.4)
    axes[2].axhline(0.0, color="#1C1917", linestyle="--", linewidth=1.0)
    _style_ax(
        axes[2],
        f"Sai phân bậc 1 của ln(y) (ADF = {adf_log_diff1['adf_stat']}, p = {adf_log_diff1['p_value_rounded']})",
        "Thời gian",
        "Diff(ln(y))",
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_monthly_calendar_boxplot(train: pd.Series, out_path: Path) -> None:
    """Plot monthly calendar effect boxplots (Month 1..12) on Train (docs/time_series.md Step 3)."""
    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=150)
    monthly_groups = [train[train.index.month == m].dropna().to_numpy() for m in range(1, 13)]
    ax.boxplot(
        monthly_groups,
        tick_labels=[f"T{m}" for m in range(1, 13)],
        patch_artist=True,
        boxprops=dict(facecolor="#0F4C5C", alpha=0.55, edgecolor="#0F4C5C"),
        medianprops=dict(color="#D95D39", linewidth=2.0),
        whiskerprops=dict(color="#475569"),
        capprops=dict(color="#475569"),
    )
    overall_med = float(train.median())
    ax.axhline(overall_med, color="#D95D39", linestyle="--", linewidth=1.3, label=f"Trung vị toàn tập Train = {overall_med:.2f}")
    _style_ax(
        ax,
        "EDA (docs/time_series.md): Hiệu ứng Lịch theo Tháng (Monthly Boxplot - Train)",
        "Tháng trong năm",
        "Doanh số",
    )
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
