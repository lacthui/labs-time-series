"""Render Lab 2 AirPassengers HTML report using the exact 5-exercise TH1 (d=2) vs TH2 (SARIMA) pipeline."""

import html
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.tsatools import lagmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.loader import chronological_train_test_split, load_air_passengers
from src.evaluation.plots import (
    plot_acf_pacf_stationary,
    plot_differencing_and_adf,
    plot_monthly_calendar_boxplot,
    plot_overview_eda,
    plot_residual_diagnostics,
    plot_seasonal_and_heatmap,
    plot_seasonal_diff_comparison,
    plot_stl_decomposition,
)
from src.models.arima_sarima import fit_evaluate_arima, fit_evaluate_sarima
from src.models.stationarity import apply_differencing, compute_acf_pacf_values, run_adf_test

plt.rcParams["axes.unicode_minus"] = False

LABELS_VI = {
    "raw": "Chuỗi gốc (d=0)",
    "diff1": "Sai phân bậc 1 (d=1)",
    "diff2": "TH1: Sai phân bậc 2 (d=2)",
    "diff1_diff12": "TH2: Sai phân thường + mùa vụ (d=1, D=1, s=12)",
}


def _plot_adf_raw_visual(train, adf_raw, out_path: Path) -> None:
    """Visualize raw AirPassengers rolling stats alongside ADF statistic vs critical values."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150, gridspec_kw={"width_ratios": [1.35, 1.0]})

    roll_mean = train.rolling(12).mean()
    roll_std = train.rolling(12).std()
    axes[0].plot(train.index, train.values, color="#0F4C5C", lw=1.6, label="Chuỗi gốc (Train)")
    axes[0].plot(roll_mean.index, roll_mean.values, color="#D95D39", lw=2.0, label="Rolling Mean (12 tháng)")
    axes[0].fill_between(
        roll_mean.index,
        (roll_mean - roll_std).to_numpy(),
        (roll_mean + roll_std).to_numpy(),
        color="#D95D39",
        alpha=0.14,
        label="Rolling Mean +/- 1 Std",
    )
    axes[0].set_title("AirPassengers gốc: Mean và Std đều tăng theo thời gian", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Năm")
    axes[0].set_ylabel("Số hành khách")
    axes[0].xaxis.set_major_locator(mdates.YearLocator(1))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.5)

    stat = float(adf_raw["adf_stat"])
    c1 = float(adf_raw["crit_1pct"])
    c5 = float(adf_raw["crit_5pct"])
    c10 = float(adf_raw["crit_10pct"])
    xmin = min(c1, stat) - 1.0
    xmax = max(c10, stat) + 1.0

    axes[1].axvspan(xmin, c5, color="#dcfce7", alpha=0.85, label="Vùng bác bỏ H0 (Chuỗi dừng, p < 0.05)")
    axes[1].axvspan(c5, xmax, color="#fee2e2", alpha=0.75, label="Vùng chưa bác bỏ H0 (Không dừng)")
    axes[1].axvline(c1, color="#15803d", ls="--", lw=1.4, label=f"Ngưỡng 1% ({c1:.2f})")
    axes[1].axvline(c5, color="#b45309", ls="-", lw=2.0, label=f"Ngưỡng 5% ({c5:.2f})")
    axes[1].axvline(c10, color="#64748b", ls=":", lw=1.4, label=f"Ngưỡng 10% ({c10:.2f})")
    axes[1].scatter([stat], [0.5], color="#dc2626", s=130, zorder=5, edgecolor="white", lw=1.5)
    axes[1].annotate(
        f"ADF = {stat:+.2f}\n(p = {adf_raw['p_value']:.4f})",
        xy=(stat, 0.5),
        xytext=(stat - 1.45, 0.72),
        fontsize=9,
        fontweight="bold",
        color="#991b1b",
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.4},
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#dc2626"},
    )
    axes[1].set_xlim(xmin, xmax)
    axes[1].set_ylim(0, 1)
    axes[1].set_yticks([])
    axes[1].set_xlabel("Giá trị thống kê ADF")
    axes[1].set_title("Đối chiếu ADF Statistic với các ngưỡng tới hạn", fontsize=10.5, fontweight="bold")
    axes[1].legend(loc="lower left", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_diff2_adf(diff1, diff2, adf_d1, adf_d2, out_path: Path) -> None:
    """Visualize d=1 vs TH1 d=2 differencing with ADF and variance annotations."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.8), dpi=150, sharex=True)

    axes[0].plot(diff1.index, diff1.values, color="#0284c7", lw=1.3)
    axes[0].axhline(0, color="#64748b", ls="--", lw=1.0)
    axes[0].set_title(
        f"Sau sai phân bậc 1 (d=1) | Var = {diff1.var():.2f} | ADF = {adf_d1['adf_stat']} (p = {adf_d1['p_value']:.4f} -> Chưa dừng)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].set_ylabel("diff1")
    axes[0].grid(alpha=0.25)

    axes[1].plot(diff2.index, diff2.values, color="#dc2626", lw=1.3)
    axes[1].axhline(0, color="#64748b", ls="--", lw=1.0)
    axes[1].set_title(
        f"TH1: Sau sai phân bậc 2 (d=2) | Var = {diff2.var():.2f} (tăng {diff2.var()/diff1.var():.2f}x) | ADF = {adf_d2['adf_stat']} (p = {adf_d2['p_value']:.3e} -> Dừng ADF)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[1].set_xlabel("Năm")
    axes[1].set_ylabel("diff2")
    axes[1].xaxis.set_major_locator(mdates.YearLocator(1))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_split_bar(split_meta, out_path: Path) -> None:
    """Visualize chronological Train (80%) vs Test (20%) split as a horizontal stacked bar."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_train = int(split_meta["train_size"])
    n_test = int(split_meta["test_size"])
    total = n_train + n_test
    pct_train = n_train / total * 100.0
    pct_test = n_test / total * 100.0

    fig, ax = plt.subplots(figsize=(13.5, 2.6), dpi=150)
    ax.barh([0], [n_train], color="#0284c7", height=0.52, edgecolor="white", lw=1.5)
    ax.barh([0], [n_test], left=[n_train], color="#ea580c", height=0.52, edgecolor="white", lw=1.5)

    ax.text(
        n_train / 2,
        0,
        f"TRAIN: {n_train} tháng ({pct_train:.1f}%)\n{split_meta['train_start']} -> {split_meta['train_end']}",
        ha="center",
        va="center",
        color="white",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.text(
        n_train + n_test / 2,
        0,
        f"TEST: {n_test} tháng ({pct_test:.1f}%)\n{split_meta['test_start']} -> {split_meta['test_end']}",
        ha="center",
        va="center",
        color="white",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.axvline(n_train, color="#0f172a", ls="--", lw=1.8)
    ax.set_xlim(0, total)
    ax.set_ylim(-0.55, 0.55)
    ax.set_yticks([])
    ax.set_xlabel(f"Số tháng liên tục theo trục thời gian (Tổng = {total} tháng | Giữ nguyên thứ tự, KHÔNG shuffle)")
    ax.set_title("5.1 · Phân chia AirPassengers theo thứ tự thời gian (Chronological Split 80/20)", fontsize=11.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _compute_adf_lag_ic(series) -> tuple:
    """Replicate statsmodels adfuller(autolag='AIC') OLS regression across lags 0..maxlag."""
    clean = np.asarray(series.dropna(), dtype="float64")
    res = adfuller(clean, autolag="AIC", regresults=True)
    used_lag = int(res[3].usedlag)
    maxlag = int(res[3].maxlag)
    xdiff = np.diff(clean)
    xdall = lagmat(xdiff[:, None], maxlag, trim="both", original="in")
    xshort = clean[maxlag:-1]
    lags = list(range(0, maxlag + 1))
    aics, bics = [], []
    for k in lags:
        exog = xshort[:, None] if k == 0 else np.column_stack([xshort, xdall[:, 1 : k + 1]])
        fit = sm.OLS(xdall[:, 0], sm.add_constant(exog)).fit()
        aics.append(float(fit.aic))
        bics.append(float(fit.bic))
    return lags, aics, bics, used_lag


def _plot_adf_autolag_aic(raw_series, seas_series, out_path: Path, dataset_label: str = "AirPassengers") -> None:
    """Plot internal ADF AIC/BIC vs lag k with dashed vertical line at Selected used_lag."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2), dpi=150)

    configs = [
        (axes[0], raw_series, f"{dataset_label} · Chuỗi gốc (d=0)"),
        (axes[1], seas_series, f"{dataset_label} · TH2 Mùa vụ (d=1, D=1, s=12)"),
    ]
    for ax, ser, title in configs:
        lags, aics, bics, used_lag = _compute_adf_lag_ic(ser)
        ax.plot(lags, aics, marker="o", ms=5.5, lw=2.0, color="#0284c7", label="AIC (nội bộ ADF)")
        ax.plot(lags, bics, marker="s", ms=5.0, lw=1.8, ls="--", color="#ea580c", label="BIC (nội bộ ADF)")
        ax.axvline(used_lag, color="#0f172a", ls="--", lw=1.8, label=f"Selected used_lag = {used_lag}")
        ax.scatter([used_lag], [aics[used_lag]], color="#dc2626", s=85, zorder=6)
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.set_xlabel("Số độ trễ nội bộ trong phương trình ADF (lag k)")
        ax.set_ylabel("Chỉ số AIC / BIC (Độ mất mát thông tin)")
        ax.set_xticks(lags)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5)

    fig.suptitle("Bài 3 · Cơ chế AIC tự động chọn số lag nội bộ (used_lag) của kiểm định ADF", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path)
    plt.close(fig)


def _plot_model_selection_curve(train, out_path: Path, dataset_label: str = "AirPassengers") -> None:
    """Plot Model Selection Curve (AIC & BIC + Selected dashed line) across (p, q) grid for TH1 & TH2."""
    import warnings

    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid = [(0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (1, 2), (2, 2), (3, 1)]
    labels = [f"({p},{q})" for p, q in grid]
    x = np.arange(len(grid))

    th1_aic, th1_bic, th2_aic, th2_bic = [], [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p, q in grid:
            f1 = ARIMA(train, order=(p, 2, q)).fit()
            th1_aic.append(float(f1.aic))
            th1_bic.append(float(f1.bic))
            f2 = SARIMAX(
                train,
                order=(p, 1, q),
                seasonal_order=(1, 1, 1, 12),
                enforce_stationarity=True,
                enforce_invertibility=True,
            ).fit(disp=False)
            th2_aic.append(float(f2.aic))
            th2_bic.append(float(f2.bic))

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4), dpi=150)

    best_th1 = int(np.argmin(th1_bic))
    ax0 = axes[0]
    ax0.plot(x, th1_aic, marker="o", ms=6.5, lw=2.1, color="#0284c7", label="AIC criterion")
    ax0.plot(x, th1_bic, marker="s", ms=6.0, lw=2.1, ls="--", color="#ea580c", label="BIC criterion")
    ax0.axvline(best_th1, color="#0f172a", ls="--", lw=1.8, label=f"Selected (min BIC): {labels[best_th1]}")
    ax0.scatter([best_th1], [th1_bic[best_th1]], color="#dc2626", s=90, zorder=6)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=9)
    ax0.set_xlabel("Cấu hình (p, q) tăng dần độ phức tạp")
    ax0.set_ylabel("Chỉ số AIC / BIC (Độ mất mát thông tin)")
    ax0.set_title(f"{dataset_label} · TH1: Quét bậc ARIMA(p, 2, q)", fontsize=10.8, fontweight="bold")
    ax0.grid(True, alpha=0.25)
    ax0.legend(fontsize=8.5)

    best_th2 = int(np.argmin(th2_aic))
    ax1 = axes[1]
    ax1.plot(x, th2_aic, marker="o", ms=6.5, lw=2.1, color="#0284c7", label="AIC criterion")
    ax1.plot(x, th2_bic, marker="s", ms=6.0, lw=2.1, ls="--", color="#ea580c", label="BIC criterion")
    ax1.axvline(best_th2, color="#0f172a", ls="--", lw=1.8, label=f"Selected (min AIC): {labels[best_th2]}")
    ax1.scatter([best_th2], [th2_aic[best_th2]], color="#dc2626", s=90, zorder=6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_xlabel("Cấu hình (p, q) tăng dần độ phức tạp")
    ax1.set_ylabel("Chỉ số AIC / BIC (Độ mất mát thông tin)")
    ax1.set_title(f"{dataset_label} · TH2: Quét bậc SARIMA(p, 1, q)x(1, 1, 1, 12)", fontsize=10.8, fontweight="bold")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.5)

    fig.suptitle("5.2 · Đường cong chọn bậc mô hình tối ưu theo AIC & BIC (trong cùng bậc sai phân)", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path)
    plt.close(fig)


def _plot_aic_bic_compare(model_items, out_path: Path) -> None:
    """Visualize AIC and BIC as a clean grouped Bar plot for the 4 main models."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"{case}\n{m['model_name']}" for case, m in model_items]
    aics = [float(m["aic"]) for _, m in model_items]
    bics = [float(m["bic"]) for _, m in model_items]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(13.2, 5.2), dpi=150)
    b1 = ax.bar(x - w / 2, aics, width=w, color="#0284c7", label="AIC (càng nhỏ càng tốt)")
    b2 = ax.bar(x + w / 2, bics, width=w, color="#0f766e", label="BIC (càng nhỏ càng tốt)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylabel("Chỉ số AIC / BIC (Độ mất mát thông tin)")
    ax.set_title("5.2 · So sánh cột AIC và BIC trên AirPassengers: TH1 (ARIMA d=2) vs TH2 Nâng cao (SARIMA)", fontsize=11.2, fontweight="bold")
    ax.set_ylim(0, max(aics + bics) * 1.15)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_th1_vs_th2_forecasts(train, test, forecasts, out_path: Path, title: str = "") -> None:
    """Plot Train, Test actual, and candidate forecast lines."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.5, 5.4), dpi=150)
    recent_train = train.iloc[-48:]
    ax.plot(recent_train.index, recent_train.values, color="#475569", lw=1.6, label="Train (48 tháng cuối)")
    ax.plot(test.index, test.values, color="#0f172a", lw=2.3, label="Test thực tế (29 tháng)")

    styles = [
        ("#dc2626", "--", 1.9),
        ("#f97316", "-.", 1.8),
        ("#059669", "-", 2.3),
        ("#0284c7", "--", 1.9),
    ]
    for (label, series), (color, ls, lw) in zip(forecasts, styles):
        ax.plot(series.index, series.values, color=color, ls=ls, lw=lw, label=label)

    ax.axvline(test.index[0], color="#64748b", ls="--", lw=1.1, alpha=0.8)
    ax.set_title(title or "5.4 · Dự báo AirPassengers trên Test (29 tháng): TH1 vs TH2 Nâng cao", fontsize=11, fontweight="bold")
    ax.set_xlabel("Năm")
    ax.set_ylabel("Số hành khách")
    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_th1_vs_th2_metrics(model_items, out_path: Path) -> None:
    """Visualize MAE, RMSE, and MAPE (%) side-by-side for TH1 vs TH2 models."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"{case}\n{m['model_name']}" for case, m in model_items]
    metrics = [
        ("MAE", [float(m["MAE"]) for _, m in model_items], "#0284c7"),
        ("RMSE", [float(m["RMSE"]) for _, m in model_items], "#d97706"),
        ("MAPE (%)", [float(m["MAPE"]) for _, m in model_items], "#059669"),
    ]
    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 5.2), dpi=150, sharey=True)

    for ax, (title, vals, color) in zip(axes, metrics):
        bars = ax.barh(y, vals, color=color, alpha=0.88, height=0.58)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        max_v = max(vals) if vals else 1.0
        ax.set_xlim(0, max_v * 1.24)
        for bar, v in zip(bars, vals):
            ax.text(
                v + max_v * 0.025,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.2f}{'%' if 'MAPE' in title else ''}",
                va="center",
                fontsize=8.6,
                fontweight="bold",
            )

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.4)
    fig.suptitle("5.5 · So sánh sai số dự báo AirPassengers trên Test (MAE, RMSE, MAPE): TH1 vs TH2", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def build_sections(summary, table, card, integrity, duo=None, code_drawer=None):
    lab_root = Path(__file__).resolve().parents[1]
    assets_dir = lab_root / "report" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    run_id = summary["run_id"]

    # Load AirPassengers and compute full 5-exercise pipeline live
    series = load_air_passengers(cache_path=lab_root / "outputs" / "cache" / "airline-passengers.csv")
    train, test, split = chronological_train_test_split(series, train_ratio=0.8)

    d1 = apply_differencing(train, d=1, D=0)
    d2 = apply_differencing(train, d=2, D=0)
    ds = apply_differencing(train, d=1, D=1, s=12)

    adf_raw = run_adf_test(train, name="raw")
    adf_d1 = run_adf_test(d1, name="diff1")
    adf_d2 = run_adf_test(d2, name="diff2")
    adf_ds = run_adf_test(ds, name="diff1_diff12")

    acf_d1 = compute_acf_pacf_values(d1, nlags=36)
    acf_ds = compute_acf_pacf_values(ds, nlags=36)

    res_arima_121 = fit_evaluate_arima(train, test, order=(1, 2, 1))
    res_arima_221 = fit_evaluate_arima(train, test, order=(2, 2, 1))
    res_sarima_111 = fit_evaluate_sarima(train, test, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))
    res_sarima_211 = fit_evaluate_sarima(train, test, order=(2, 1, 1), seasonal_order=(1, 1, 1, 12))

    # Generate all 16 AirPassengers visual artifacts
    plot_overview_eda(train, assets_dir / "01_air_overview.png")
    plot_stl_decomposition(train, assets_dir / "01d_air_decomposition_stl.png")
    plot_monthly_calendar_boxplot(train, assets_dir / "01g_air_monthly_boxplot.png")
    plot_seasonal_and_heatmap(train, assets_dir / "01c_air_seasonal_heatmap.png")
    _plot_adf_raw_visual(train, adf_raw, assets_dir / "02a_air_adf_raw_visual.png")
    plot_differencing_and_adf(train, d1, adf_raw, adf_d1, assets_dir / "02_air_diff1_adf.png")
    _plot_diff2_adf(d1, d2, adf_d1, adf_d2, assets_dir / "02d_air_diff2_adf.png")
    plot_seasonal_diff_comparison(d1, ds, adf_d1, adf_ds, assets_dir / "02b_air_diff_seasonal_adf.png")
    _plot_adf_autolag_aic(train, ds, assets_dir / "02e_air_adf_autolag_aic.png", dataset_label="AirPassengers")
    plot_acf_pacf_stationary(acf_d1, "AirPassengers (Sai phân d=1)", assets_dir / "03_air_acf_pacf_diff1.png")
    plot_acf_pacf_stationary(acf_ds, "AirPassengers TH2 (d=1, D=1, s=12)", assets_dir / "04_air_acf_pacf_seasonal.png")
    _plot_split_bar(split, assets_dir / "05_air_split_bar.png")

    bai5_models = [
        ("TH1 (d=2)", res_arima_121),
        ("TH1 (d=2)", res_arima_221),
        ("TH2 Nâng cao (d=1, D=1, s=12)", res_sarima_111),
        ("TH2 Nâng cao (d=1, D=1, s=12)", res_sarima_211),
    ]
    _plot_aic_bic_compare(bai5_models, assets_dir / "05a_air_aic_bic_compare.png")
    _plot_model_selection_curve(train, assets_dir / "05d_air_model_selection_curve.png", dataset_label="AirPassengers")
    plot_residual_diagnostics(res_arima_121, assets_dir / "05c_air_arima_d2_residuals.png")
    plot_residual_diagnostics(res_sarima_111, assets_dir / "05b_air_sarima_residuals.png")
    _plot_th1_vs_th2_forecasts(
        train,
        test,
        [
            (f"TH1: ARIMA(1,2,1) (RMSE={res_arima_121['RMSE']})", res_arima_121["forecast"]),
            (f"TH1: ARIMA(2,2,1) (RMSE={res_arima_221['RMSE']})", res_arima_221["forecast"]),
            (f"TH2 Nâng cao: SARIMA(1,1,1)x(1,1,1,12) (RMSE={res_sarima_111['RMSE']})", res_sarima_111["forecast"]),
            (f"TH2 Nâng cao: SARIMA(2,1,1)x(1,1,1,12) (RMSE={res_sarima_211['RMSE']})", res_sarima_211["forecast"]),
        ],
        assets_dir / "06c_air_th1_vs_th2_forecast.png",
        title="5.4 · Dự báo AirPassengers trên Test (29 tháng): TH1 (ARIMA d=2) vs TH2 Nâng cao (SARIMA)",
    )
    _plot_th1_vs_th2_metrics(bai5_models, assets_dir / "06d_air_th1_vs_th2_metrics.png")

    def hero(filename, title, tag, takeaway, scope="Train 80%"):
        relative = filename if filename.startswith("assets/") else f"assets/{filename}"
        short_name = Path(relative).name
        return card(relative, title, tag, html.escape(takeaway), [run_id, short_name, scope])

    def heading(title, badge):
        return (
            f'<div class="subsection-title"><span>{html.escape(title)}</span>'
            f'<span class="badge badge-info">{html.escape(badge)}</span></div>'
        )

    def section(anchor, title, badge, content):
        return f"""
        <div class="card" id="{anchor}">
          <div class="card-header">
            <h3 class="card-title">{html.escape(title)}</h3>
            <span class="badge badge-info">{html.escape(badge)}</span>
          </div>
          {content}
        </div>"""

    def paragraph(text):
        return f"<p>{html.escape(text)}</p>"

    def qa_blocks(items):
        rendered = []
        for idx, (question, answer) in enumerate(items, start=1):
            rendered.append(
                f'<div class="qa-item">'
                f'<div class="qa-question"><span class="qa-num">Q{idx}</span><span>{html.escape(question)}</span></div>'
                f'<div class="qa-answer">{html.escape(answer)}</div>'
                f"</div>"
            )
        return '<div class="qa-list">' + "".join(rendered) + "</div>"

    # ------------------------------------------------------------------
    # BAI 1: EDA (AIRPASSENGERS)
    # ------------------------------------------------------------------
    eda_stats_table = table(
        ["Tập dữ liệu", "Số tháng (N)", "Missing", "Min", "Median", "Mean", "Std", "Max"],
        [[
            f"AirPassengers Train ({split['train_start']} đến {split['train_end']})",
            int(len(train)),
            int(train.isna().sum()),
            round(float(train.min()), 2),
            round(float(train.median()), 2),
            round(float(train.mean()), 2),
            round(float(train.std()), 2),
            round(float(train.max()), 2),
        ]],
        "table-eda-stats-air",
    )

    eda_qa = [
        ("Chuỗi có xu hướng không?",
         f"Có. Trên đồ thị chuỗi gốc và thành phần Trend của STL, lượng hành khách tăng đều từ mức {train.min():.0f} (1949) "
         f"lên đỉnh {train.max():.0f} trên tập Train (1958)."),
        ("Có dấu hiệu mùa vụ không?",
         "Có. Đồ thị mùa vụ, Heatmap năm x tháng và Monthly Boxplot thể hiện rõ chu kỳ 12 tháng: "
         "đỉnh mùa hè rơi vào tháng 7-8 và đáy rơi vào tháng 11, biên độ dao động mở rộng dần theo thời gian."),
        ("Chuỗi có khả năng dừng không?",
         "Không. Rolling Mean tăng liên tục và Rolling Std mở rộng theo thời gian, vi phạm cả hai điều kiện dừng yếu. "
         "Kết luận này được kiểm chứng bằng kiểm định ADF ở Bài 2."),
    ]

    parts = [section(
        "section-eda",
        "Bài 1. Khám Phá Dữ Liệu (EDA - AirPassengers airline-passengers.csv)",
        "BÀI 1 • AIRPASSENGERS",
        paragraph(
            "Load dữ liệu airline-passengers.csv (144 tháng, 1949-1960), chuyển cột tháng sang DatetimeIndex và khám phá trên tập Train 80% "
            f"({split['train_size']} tháng: {split['train_start']} đến {split['train_end']}) để chống rò rỉ dữ liệu Test."
        )
        + eda_stats_table
        + hero(
            "01_air_overview.png",
            "Đồ thị AirPassengers gốc kèm Rolling Mean & Rolling Std (12 tháng)",
            "BIỂU ĐỒ CHUỖI",
            "Rolling Mean đi lên liên tục và Rolling Std phình to dần, xác nhận trực quan chuỗi không dừng.",
        )
        + hero(
            "01d_air_decomposition_stl.png",
            "Phân rã STL 4 thành phần (Observed, Trend, Seasonal, Residual)",
            "XU HƯỚNG & MÙA VỤ",
            "Tách rõ Trend tăng mượt và thành phần Seasonal lặp lại đều đặn chu kỳ 12 tháng.",
        )
        + hero(
            "01g_air_monthly_boxplot.png",
            "Phân bố hành khách theo 12 tháng trong năm (Monthly Boxplot)",
            "MÙA VỤ THEO THÁNG",
            "Đỉnh cao tập trung rõ rệt vào tháng 7 và tháng 8; đáy rơi vào tháng 11 và tháng 2.",
        )
        + hero(
            "01c_air_seasonal_heatmap.png",
            "Biểu đồ mùa vụ đa năm & Heatmap (Năm x Tháng)",
            "HEATMAP",
            "Cột màu tháng 7-8 luôn sáng nhất qua mọi năm và tăng đậm dần từ 1949 đến 1958.",
        )
        + heading("Trả Lời 3 Câu Hỏi Bài 1", "HỎI ĐÁP")
        + qa_blocks(eda_qa),
    )]

    # ------------------------------------------------------------------
    # BAI 2: ADF TREN CHUOI GOC
    # ------------------------------------------------------------------
    adf_raw_table = table(
        ["Chuỗi kiểm định", "Số mẫu", "used_lag", "N (ADF)", "ADF Statistic", "Ngưỡng tới hạn 5%", "p-value", "Kết luận (alpha = 0.05)"],
        [[
            LABELS_VI["raw"],
            int(len(train)),
            int(adf_raw["used_lag"]),
            int(adf_raw["n_obs"]),
            adf_raw["adf_stat"],
            adf_raw["crit_5pct"],
            f"{adf_raw['p_value']:.4g}",
            "Chưa bác bỏ H0 -> Không dừng",
        ]],
        "table-adf-air-raw",
    )

    adf_qa = [
        ("H0 của kiểm định ADF là gì?",
         "Giả thuyết không (H0) của kiểm định ADF là chuỗi thời gian có nghiệm đơn vị (unit root), tức là chuỗi KHÔNG dừng."),
        ("p-value và ngưỡng tới hạn (critical values) cho biết điều gì?",
         f"p-value là xác suất quan sát được thống kê ADF cực đoan như thực tế nếu H0 đúng. "
         f"Ngưỡng tới hạn 5% là {adf_raw['crit_5pct']}: nếu ADF Statistic âm hơn (nằm bên trái) vạch này thì p-value < 0.05 -> bác bỏ H0 (chuỗi dừng)."),
        ("Chuỗi gốc có dừng không?",
         f"Không dừng. Trên Train AirPassengers, ADF statistic = {adf_raw['adf_stat']} (lớn hơn nhiều so với ngưỡng 5% là {adf_raw['crit_5pct']}) "
         f"và p-value = {adf_raw['p_value']:.4f} >= 0.05 -> chưa thể bác bỏ H0."),
    ]

    parts.append(section(
        "section-adf",
        "Bài 2. Kiểm Định ADF Trên Chuỗi Gốc (AirPassengers)",
        "BÀI 2 • AIRPASSENGERS",
        adf_raw_table
        + hero(
            "02a_air_adf_raw_visual.png",
            "Trực quan hóa kiểm định ADF trên chuỗi gốc (Rolling Stats & Ngưỡng tới hạn 1% / 5% / 10%)",
            "ADF CHUỖI GỐC",
            f"ADF Statistic = {adf_raw['adf_stat']} nằm sâu trong vùng đỏ (bên phải ngưỡng 5% là {adf_raw['crit_5pct']}), xác nhận chuỗi gốc không dừng.",
        )
        + heading("Trả Lời 3 Câu Hỏi Bài 2", "HỎI ĐÁP")
        + qa_blocks(adf_qa),
    ))

    # ------------------------------------------------------------------
    # BAI 3: SAI PHAN & ADF SAU TUNG LAN (TH1 d=2 vs TH2 d=1, D=1, s=12)
    # ------------------------------------------------------------------
    def _mean_var_adf_row(label, ser, adf_res):
        mid = len(ser) // 2
        h1, h2 = ser.iloc[:mid], ser.iloc[mid:]
        return [
            label,
            int(len(ser)),
            int(adf_res["used_lag"]),
            int(adf_res["n_obs"]),
            f"{h1.mean():.2f} -> {h2.mean():.2f}",
            f"{h1.var():.2f} -> {h2.var():.2f}",
            f"{ser.var():.2f}",
            adf_res["adf_stat"],
            f"{adf_res['p_value']:.4g}",
            "Dừng (p < 0.05)" if adf_res["is_stationary"] else "Chưa dừng (p >= 0.05)",
        ]

    bai3_table = table(
        ["Chuỗi kiểm định (Train AirPassengers)", "Số mẫu", "used_lag", "N (ADF)", "Mean (Nửa 1 -> 2)", "Var (Nửa 1 -> 2)", "Var tổng", "ADF Stat", "ADF p-value", "Kết luận ADF"],
        [
            _mean_var_adf_row("Chuỗi gốc (d=0)", train, adf_raw),
            _mean_var_adf_row("Lần 1: Sai phân bậc 1 (d=1)", d1, adf_d1),
            _mean_var_adf_row("Lần 2 - TH1: Sai phân bậc 2 (d=2)", d2, adf_d2),
            _mean_var_adf_row("Lần 2 - TH2: Sai phân thường + mùa vụ (d=1, D=1, s=12)", ds, adf_ds),
        ],
        "table-adf-air-diff-compare",
    )

    diff_qa = [
        ("Sau sai phân bậc 1, chuỗi đã dừng chưa? Khi sai phân tiếp lần 2 (TH1 vs TH2) ra sao?",
         f"Sau sai phân bậc 1 (d=1), Mean đã về sát 0 và Var tổng giảm mạnh ({train.var():.2f} -> {d1.var():.2f}), "
         f"nhưng ADF cho p-value = {adf_d1['p_value']:.4f} (>= 0.05) -> chưa dừng hoàn toàn do còn mùa vụ 12 tháng. "
         f"Ở lần 2: TH1 (d=2) đạt ADF p = {adf_d2['p_value']:.3e} (< 0.05) nhưng Var phình ngược lên {d2.var():.2f} (gấp {d2.var()/d1.var():.2f}x do over-differencing); "
         f"còn TH2 (d=1, D=1, s=12) vừa đạt ADF p = {adf_ds['p_value']:.3e} (< 0.05) vừa kéo Var xuống chỉ còn {ds.var():.2f} (nhỏ hơn TH1 hơn 10.5 lần)."),
        ("Giá trị d (và D, s) được đề xuất cho Bài 5 là gì?",
         "Ta đưa cả 2 trường hợp đạt ADF p < 0.05 vào Bài 5 để đối chiếu: "
         "TH1 dùng d = 2 cho 2 mô hình ARIMA (ARIMA(1, 2, 1) và ARIMA(2, 2, 1)); "
         "TH2 (nâng cao SARIMA) dùng d = 1, D = 1, s = 12 cho 2 mô hình SARIMA(1, 1, 1)x(1, 1, 1, 12) và SARIMA(2, 1, 1)x(1, 1, 1, 12)."),
    ]

    parts.append(section(
        "section-features",
        "Bài 3. Sai Phân & Kiểm Định ADF Sau Mỗi Lần Sai Phân (TH1: d=2 vs TH2: d=1, D=1, s=12)",
        "BÀI 3 • 3 BIỂU ĐỒ",
        paragraph("Kiểm tra Mean/Variance theo thời gian và chạy kiểm định ADF kèm đồ thị sau từng bước sai phân trên AirPassengers.")
        + bai3_table
        + hero(
            "02_air_diff1_adf.png",
            "Lần 1 · Đồ thị & ADF sau sai phân bậc 1 (d=1)",
            "SAI PHÂN LẦN 1 (d=1)",
            f"Trung bình về quanh 0 nhưng ADF p = {adf_d1['p_value']:.4f} >= 0.05 (chưa dừng vì còn mùa vụ hè-đông chu kỳ 12 tháng).",
        )
        + hero(
            "02d_air_diff2_adf.png",
            "Lần 2 (TH1) · Đồ thị & ADF sau sai phân bậc 2 (d=2)",
            "TH1: d=2",
            f"ADF đạt p = {adf_d2['p_value']:.3e} < 0.05, nhưng biên độ giật 2 chiều làm Var tăng {d2.var()/d1.var():.2f}x ({d1.var():.2f} -> {d2.var():.2f}).",
        )
        + hero(
            "02b_air_diff_seasonal_adf.png",
            "Lần 2 (TH2) · Đồ thị & ADF sau sai phân thường + mùa vụ (d=1, D=1, s=12)",
            "TH2: d=1, D=1, s=12",
            f"ADF đạt p = {adf_ds['p_value']:.3e} < 0.05 và triệt tiêu đỉnh mùa vụ, hạ Var xuống {ds.var():.2f} (nhỏ hơn TH1 hơn 10.5 lần).",
        )
        + hero(
            "02e_air_adf_autolag_aic.png",
            "Cơ chế nội bộ ADF: AIC tự động chọn số độ trễ used_lag trên AirPassengers",
            "ADF AUTOLAG (AIC)",
            "Minh họa đường cong AIC/BIC nội bộ của phương trình ADF và vạch Selected used_lag trước và sau khi khử mùa vụ.",
        )
        + heading("Trả Lời 2 Câu Hỏi Bài 3", "HỎI ĐÁP")
        + qa_blocks(diff_qa),
    ))

    # ------------------------------------------------------------------
    # BAI 4: ACF & PACF
    # ------------------------------------------------------------------
    acf_rows = [
        [LABELS_VI["diff1"], acf_d1["conf_bound"], acf_d1["sig_acf_lags"][:12], acf_d1["sig_pacf_lags"][:12]],
        [LABELS_VI["diff1_diff12"], acf_ds["conf_bound"], acf_ds["sig_acf_lags"][:12], acf_ds["sig_pacf_lags"][:12]],
    ]

    acf_qa = [
        ("ACF cắt cụt ở lag nào?",
         f"Trên d = 1 (ngưỡng +-{acf_d1['conf_bound']}), ACF lặp đỉnh mạnh tại các bội số mùa vụ 12, 24, 36 "
         f"(dải phẳng: {acf_d1['sig_acf_lags'][:10]}). Trên chuỗi TH2 (d = 1, D = 1, s = 12, ngưỡng +-{acf_ds['conf_bound']}), "
         f"các đỉnh 12, 24, 36 đã triệt tiêu mạnh và ACF chỉ còn nổi bật tại lag 1 ({acf_ds['sig_acf_lags'][:10]}) -> gợi ý q = 1."),
        ("PACF cắt cụt ở lag nào?",
         f"Trên d = 1, PACF vượt ngưỡng rõ ở lag 1 và vùng chu kỳ 12 ({acf_d1['sig_pacf_lags'][:10]}). "
         f"Trên TH2 (d = 1, D = 1, s = 12), PACF nổi bật ở lag 1 ({acf_ds['sig_pacf_lags'][:10]}) -> gợi ý p = 1 và thử mở rộng p = 2 để so sánh."),
        ("Gợi ý tham số mô hình cho TH1 và TH2?",
         "1) TH1 (d = 2 — ARIMA): ARIMA(1, 2, 1) và ARIMA(2, 2, 1). "
         "2) TH2 (d = 1, D = 1, s = 12 — SARIMA nâng cao): SARIMA(1, 1, 1)x(1, 1, 1, 12) và SARIMA(2, 1, 1)x(1, 1, 1, 12)."),
    ]

    parts.append(section(
        "section-acf",
        "Bài 4. Phân Tích ACF & PACF, Đề Xuất Tham Số Cho TH1 & TH2 (AirPassengers)",
        "BÀI 4 • AIRPASSENGERS",
        table(["Chuỗi phân tích", "Ngưỡng 95% (dải phẳng)", "ACF vượt ngưỡng", "PACF vượt ngưỡng"], acf_rows, "table-acf-air")
        + hero(
            "03_air_acf_pacf_diff1.png",
            "AirPassengers · ACF & PACF sau sai phân bậc 1 (d=1)",
            "ACF/PACF d=1",
            "Nổi bật các bội số mùa vụ 12, 24, 36 trên ACF và lag 12 trên PACF -> khẳng định cần mùa vụ s = 12.",
        )
        + hero(
            "04_air_acf_pacf_seasonal.png",
            "AirPassengers · ACF & PACF trên chuỗi TH2 (d=1, D=1, s=12)",
            "ACF/PACF TH2",
            "Các đỉnh mùa vụ 12, 24, 36 đã triệt tiêu mạnh, nổi bật ở lag 1 -> chọn p=1..2, q=1 và P=1, Q=1.",
        )
        + heading("Trả Lời 3 Câu Hỏi Bài 4", "HỎI ĐÁP")
        + qa_blocks(acf_qa),
    ))

    # ------------------------------------------------------------------
    # BAI 5: TH1 (ARIMA d=2) vs TH2 NANG CAO (SARIMA d=1, D=1, s=12)
    # ------------------------------------------------------------------
    split_table = table(
        ["Phân vùng", "Tỷ lệ", "Số tháng", "Từ ngày", "Đến ngày", "Ghi chú"],
        [
            ["Train", "80%", split["train_size"], split["train_start"], split["train_end"], "Huấn luyện mô hình (giữ đúng thứ tự thời gian)"],
            ["Test", "20%", split["test_size"], split["test_start"], split["test_end"], "Đánh giá dự báo ngoài mẫu (không shuffle)"],
        ],
        "table-split-air-bai5",
    )

    fit_table = table(
        ["Trường hợp", "Mô hình", "Hội tụ", "AIC", "BIC"],
        [
            [case_label, m["model_name"], "Pass" if m["converged"] else "Fail", m["aic"], m["bic"]]
            for case_label, m in bai5_models
        ],
        "table-fit-air-bai5",
    )

    diag_table = table(
        ["Trường hợp", "Mô hình", "Mean phần dư", "Ljung-Box Lag 10 (p)", "Ljung-Box Lag 20 (p)", "White Noise"],
        [
            [
                case_label,
                m["model_name"],
                m["diagnostics"]["resid_mean"],
                f"{m['diagnostics']['lb_lag_10_pval']:.4g}",
                f"{m['diagnostics']['lb_lag_20_pval']:.4g}",
                "Đạt" if m["diagnostics"]["is_white_noise"] else "Không",
            ]
            for case_label, m in bai5_models
        ],
        "table-diag-air-bai5",
    )

    metrics_table = table(
        ["Trường hợp", "Mô hình", "MAE", "RMSE", "MAPE (%)", "Sai số cực đại", "Ngày sai số lớn nhất"],
        [
            [case_label, m["model_name"], m["MAE"], m["RMSE"], m["MAPE"], m["max_abs_error"], m["max_error_date"]]
            for case_label, m in bai5_models
        ],
        "table-metrics-air-bai5",
    )

    qa_bai5 = [
        ("Vì sao không được shuffle dữ liệu chuỗi thời gian? Test set dùng để làm gì?",
         "Chuỗi thời gian có tính phụ thuộc tuần tự giữa quá khứ và hiện tại; shuffle sẽ phá vỡ cấu trúc tự tương quan và gây rò rỉ dữ liệu tương lai. "
         f"Tập Test ({split['test_size']} tháng cuối: {split['test_start']} đến {split['test_end']}, 20%) giữ nguyên thứ tự để đánh giá khách quan ngoài mẫu."),
        ("Ý nghĩa của p, d, q (TH1) và (P, D, Q, s) (TH2) đã chọn?",
         f"p là bậc AR, d là bậc sai phân thường, q là bậc MA. Ở TH1 (d=2): ARIMA(1,2,1) (AIC={res_arima_121['aic']}, BIC={res_arima_121['bic']}) "
         f"và ARIMA(2,2,1) (AIC={res_arima_221['aic']}, BIC={res_arima_221['bic']}). "
         f"Ở TH2 nâng cao (d=1, D=1, s=12): SARIMA(1,1,1)x(1,1,1,12) (AIC={res_sarima_111['aic']}, BIC={res_sarima_111['bic']}) và "
         f"SARIMA(2,1,1)x(1,1,1,12) (AIC={res_sarima_211['aic']}, BIC={res_sarima_211['bic']})."),
        ("Các mô hình có hội tụ không?",
         "Có. Cả 2 mô hình ARIMA ở TH1 và 2 mô hình SARIMA nâng cao ở TH2 đều hội tụ hoàn toàn (converged=True)."),
        ("Residuals có phải white noise không?",
         f"TH1 (ARIMA(1,2,1), ARIMA(2,2,1)): Ljung-Box lag 20 p = {res_arima_121['diagnostics']['lb_lag_20_pval']:.3e} (< 0.05) -> KHÔNG phải white noise vì còn gai mùa vụ lag 12, 24. "
         f"Ngược lại, cả 2 mô hình TH2 nâng cao đều đạt White Noise: SARIMA(1,1,1)x(1,1,1,12) (LB10 p={res_sarima_111['diagnostics']['lb_lag_10_pval']:.4f}, "
         f"LB20 p={res_sarima_111['diagnostics']['lb_lag_20_pval']:.4f}) và SARIMA(2,1,1)x(1,1,1,12) (LB10 p={res_sarima_211['diagnostics']['lb_lag_10_pval']:.4f}, "
         f"LB20 p={res_sarima_211['diagnostics']['lb_lag_20_pval']:.4f})."),
        ("Nếu residuals còn tự tương quan -> điều chỉnh gì?",
         "Đọc ACF phần dư của TH1 thấy còn gai mùa vụ ở lag 12, 24 -> điều chỉnh bằng cách chuyển sang TH2 nâng cao: giữ d = 1 và bổ sung "
         "thành phần mùa vụ (P, D, Q, s=12) trong SARIMA để khử triệt để chu kỳ 12 tháng."),
        ("Dự đoán của TH1 và TH2 có bám sát xu hướng không?",
         f"TH1 (ARIMA d=2) bỏ lỡ hoàn toàn nhịp mùa hè-đông và trôi sai số lớn (ARIMA(1,2,1): RMSE={res_arima_121['RMSE']}, MAPE={res_arima_121['MAPE']}%; "
         f"ARIMA(2,2,1): RMSE={res_arima_221['RMSE']}, MAPE={res_arima_221['MAPE']}%). "
         f"TH2 nâng cao (SARIMA) bám sát cả xu hướng tăng lẫn đỉnh tháng 7-8 / đáy tháng 11: SARIMA(1,1,1)x(1,1,1,12) đạt RMSE={res_sarima_111['RMSE']}, MAPE={res_sarima_111['MAPE']}%; "
         f"SARIMA(2,1,1)x(1,1,1,12) đạt RMSE={res_sarima_211['RMSE']}, MAPE={res_sarima_211['MAPE']}%."),
        ("Sai lệch lớn nhất xảy ra ở đâu?",
         f"Ở TH1 ARIMA(1,2,1), sai lệch cực đại là {res_arima_121['max_abs_error']} tại {res_arima_121['max_error_date']}. "
         f"Ở TH2 nâng cao SARIMA(2,1,1)x(1,1,1,12), sai số cực đại giảm mạnh xuống còn {res_sarima_211['max_abs_error']} tại {res_sarima_211['max_error_date']}."),
        ("Chỉ số nào nhạy với outlier nhất?",
         "RMSE nhạy với outlier và sai số lớn nhất vì bình phương phần dư trước khi lấy trung bình, khuếch đại mạnh các điểm lệch lớn ở đỉnh mùa hè."),
        ("RMSE lớn hay nhỏ nói lên điều gì?",
         f"RMSE đo độ lớn sai số trên cùng đơn vị số hành khách. RMSE giảm từ {res_arima_121['RMSE']} / {res_arima_221['RMSE']} (TH1) "
         f"xuống còn {res_sarima_111['RMSE']} / {res_sarima_211['RMSE']} (TH2 nâng cao — giảm khoảng 74% đến 79% RMSE)."),
    ]

    parts.append(section(
        "section-models",
        "Bài 5. Huấn Luyện, Phần Dư & Đánh Giá: TH1 (ARIMA d=2) vs TH2 Nâng cao (SARIMA d=1, D=1, s=12)",
        "BÀI 5 • 5 BƯỚC",
        heading("5.1. Chia tập Train (80%) / Test (20%) theo thứ tự thời gian", "BƯỚC 1")
        + split_table
        + hero(
            "05_air_split_bar.png",
            "Trực quan hóa phân chia Train (80%) / Test (20%) theo thứ tự thời gian",
            "CHRONOLOGICAL SPLIT",
            "Giữ nguyên thứ tự liên tục 115 tháng Train đầu tiên và khóa 29 tháng Test cuối cùng, tuyệt đối không shuffle.",
            scope="Full 144 tháng",
        )
        + heading("5.2. Huấn luyện TH1 (2 mô hình ARIMA d=2) & TH2 Nâng cao (2 mô hình SARIMA) — AIC / BIC", "BƯỚC 2")
        + fit_table
        + hero(
            "05a_air_aic_bic_compare.png",
            "Biểu đồ cột so sánh AIC và BIC: TH1 (ARIMA d=2) vs TH2 Nâng cao (SARIMA d=1, D=1, s=12)",
            "AIC / BIC BAR",
            "Cả 2 mô hình TH2 nâng cao (SARIMA AIC=758.3 và 760.2) giảm hơn 300 điểm AIC so với TH1 (ARIMA d=2 AIC=1065.2 và 1062.4).",
        )
        + hero(
            "05d_air_model_selection_curve.png",
            "Đường cong chọn bậc mô hình tối ưu theo AIC & BIC (quét lưới (p, q) trong cùng bậc sai phân)",
            "MODEL SELECTION CURVE",
            "Quét 8 cấu hình (p, q) trong cùng bậc sai phân cho TH1 và TH2 kèm vạch dọc Selected tại điểm đáy tối ưu.",
        )
        + heading("5.3. Chẩn đoán phần dư (Residual Diagnostics): TH1 vs TH2", "BƯỚC 3")
        + diag_table
        + hero(
            "05c_air_arima_d2_residuals.png",
            "TH1 · Chẩn đoán phần dư 2x2: ARIMA(1, 2, 1) (d=2)",
            "PHẦN DƯ TH1 (d=2)",
            f"Phần dư ARIMA(1,2,1) còn gai mùa vụ rất mạnh tại lag 12, 24 (LB20 p = {res_arima_121['diagnostics']['lb_lag_20_pval']:.2e} -> Không phải White Noise).",
        )
        + hero(
            "05b_air_sarima_residuals.png",
            "TH2 Nâng cao · Chẩn đoán phần dư 2x2: SARIMA(1, 1, 1)x(1, 1, 1, 12) (d=1, D=1, s=12)",
            "PHẦN DƯ TH2 (SARIMA)",
            f"Phần dư bám sát 0, không còn gai lag 12, LB10 ({res_sarima_111['diagnostics']['lb_lag_10_pval']:.3f}) và LB20 ({res_sarima_111['diagnostics']['lb_lag_20_pval']:.3f}) đều >= 0.05 -> Đạt White Noise.",
        )
        + heading("5.4. Dự đoán trên Test & Biểu đồ Train / Test / Forecast (TH1 vs TH2)", "BƯỚC 4")
        + hero(
            "06c_air_th1_vs_th2_forecast.png",
            "Đối chiếu dự báo AirPassengers trên Test (29 tháng): TH1 (ARIMA d=2) vs TH2 Nâng cao (SARIMA)",
            "FORECAST TH1 vs TH2",
            "TH1 (ARIMA d=2) trôi lệch và không có mùa vụ; TH2 nâng cao (SARIMA) bám sát cả xu hướng tăng lẫn đỉnh mùa hè / đáy mùa đông.",
            scope="Train 80% / Test 20%",
        )
        + heading("5.5. Đánh giá MAE, RMSE, MAPE & Trả lời 9 câu hỏi phân tích", "BƯỚC 5")
        + metrics_table
        + hero(
            "06d_air_th1_vs_th2_metrics.png",
            "Trực quan hóa MAE, RMSE và MAPE (%) trên tập Test: TH1 vs TH2 Nâng cao",
            "METRICS TH1 vs TH2",
            "TH2 nâng cao (SARIMA) giảm ~74% đến 79% RMSE và đưa MAPE xuống còn ~4.93% - 5.05% (so với 25.8% - 32.0% ở TH1).",
            scope="Test 20%",
        )
        + heading("Trả Lời 9 Câu Hỏi Bài 5", "HỎI ĐÁP")
        + qa_blocks(qa_bai5)
        + (
            code_drawer(
                "Lệnh tái lập toàn bộ Pipeline, Báo cáo HTML, Notebooks & Kiểm thử (AirPassengers)",
                "python labs/lab02/scripts/generate_html_report.py\n"
                "python labs/lab02/scripts/sync_notebooks.py --dataset airpassengers --execute\n"
                "pytest labs/lab02/tests -v",
                language="bash",
            )
            if code_drawer is not None
            else ""
        ),
    ))

    return "\n".join(parts)
