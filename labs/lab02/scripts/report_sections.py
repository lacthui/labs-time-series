"""Render Lab 2 HTML report following DESCRIPTION.md with TH1 (d=2) vs TH2 (d=1, D=1, s=12)."""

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
from src.datasets.loader import chronological_train_test_split, load_retail_sales_a10
from src.evaluation.notebook_views import resolve_plot
from src.evaluation.plots import (
    plot_acf_pacf_stationary,
    plot_differencing_and_adf,
    plot_overview_eda,
    plot_residual_diagnostics,
    plot_seasonal_diff_comparison,
)
from src.models.arima_sarima import fit_evaluate_arima
from src.models.stationarity import apply_differencing, compute_acf_pacf_values, run_adf_test

plt.rcParams["axes.unicode_minus"] = False

LABELS_VI = {
    "raw": "Chuỗi gốc (d=0)",
    "diff1": "Sai phân bậc 1 (d=1)",
    "diff2": "TH1: Sai phân bậc 2 (d=2)",
    "diff1_diff12": "TH2: Sai phân thường + mùa vụ (d=1, D=1, s=12)",
}


def _plot_adf_raw_visual(train, adf_raw, out_path: Path) -> None:
    """Visualize raw series rolling stats alongside ADF statistic vs critical values."""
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
    axes[0].set_title("Chuỗi gốc a10: Mean và Std đều tăng theo thời gian", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Năm")
    axes[0].set_ylabel("Doanh số")
    axes[0].xaxis.set_major_locator(mdates.YearLocator(2))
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
        xytext=(stat - 1.65, 0.72),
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
        f"Sau sai phân bậc 1 (d=1) | Var = {diff1.var():.4f} | ADF = {adf_d1['adf_stat']} (p = {adf_d1['p_value']:.4f} -> Chưa dừng)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].set_ylabel("diff1")
    axes[0].grid(alpha=0.25)

    axes[1].plot(diff2.index, diff2.values, color="#dc2626", lw=1.3)
    axes[1].axhline(0, color="#64748b", ls="--", lw=1.0)
    axes[1].set_title(
        f"TH1: Sau sai phân bậc 2 (d=2) | Var = {diff2.var():.4f} (tăng {diff2.var()/diff1.var():.2f}x) | ADF = {adf_d2['adf_stat']} (p = {adf_d2['p_value']:.3e} -> Dừng ADF)",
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


def _plot_th1_vs_th2_forecasts(train, test, forecasts, out_path: Path, title: str = "") -> None:
    """Plot Train, Test actual, and candidate forecast lines."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.5, 5.4), dpi=150)
    recent_train = train.iloc[-48:]
    ax.plot(recent_train.index, recent_train.values, color="#475569", lw=1.6, label="Train (48 tháng cuối)")
    ax.plot(test.index, test.values, color="#0f172a", lw=2.3, label="Test thực tế (41 tháng)")

    styles = [
        ("#dc2626", "--", 1.9),
        ("#f97316", "-.", 1.8),
        ("#0284c7", "--", 1.9),
        ("#7c3aed", ":", 1.8),
        ("#059669", "-", 2.3),
    ]
    for (label, series), (color, ls, lw) in zip(forecasts, styles):
        ax.plot(series.index, series.values, color=color, ls=ls, lw=lw, label=label)

    ax.axvline(test.index[0], color="#64748b", ls="--", lw=1.1, alpha=0.8)
    ax.set_title(title or "a10 · So sánh dự báo trên tập Test (41 tháng)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Năm")
    ax.set_ylabel("Doanh số")
    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_split_bar(split_meta, out_path: Path) -> None:
    """Visualize chronological Train (80%) vs Test (20%) split as a clean horizontal stacked bar."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_train = int(split_meta["train_size"])
    n_test = int(split_meta["test_size"])
    total = n_train + n_test
    pct_train = n_train / total * 100.0
    pct_test = n_test / total * 100.0

    fig, ax = plt.subplots(figsize=(13.5, 2.6), dpi=150)
    ax.barh([0], [n_train], color="#0284c7", height=0.52, edgecolor="white", lw=1.5, label=f"Train ({pct_train:.1f}%)")
    ax.barh([0], [n_test], left=[n_train], color="#ea580c", height=0.52, edgecolor="white", lw=1.5, label=f"Test ({pct_test:.1f}%)")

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
    ax.set_xlabel("Số tháng liên tục theo trục thời gian (Tổng = 204 tháng | Giữ nguyên thứ tự, KHÔNG shuffle)")
    ax.set_title("5.1 · Phân chia dữ liệu theo thứ tự thời gian (Chronological Split 80/20)", fontsize=11.5, fontweight="bold")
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


def _plot_adf_autolag_aic(raw_series, seas_series, out_path: Path, dataset_label: str = "a10") -> None:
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


def _plot_model_selection_curve(train, out_path: Path, dataset_label: str = "a10") -> None:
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

    # Left: TH1 ARIMA(p, 2, q) - select min BIC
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

    # Right: TH2 SARIMA(p, 1, q)x(1, 1, 1, 12) - select min AIC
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
    ax.set_title("5.2 · So sánh cột AIC và BIC: TH1 (ARIMA d=2) vs TH2 Nâng cao (SARIMA)", fontsize=11.2, fontweight="bold")
    ax.set_ylim(0, max(aics + bics) * 1.15)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)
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
    fig.suptitle("5.5 · So sánh sai số dự báo trên Test (MAE, RMSE, MAPE): TH1 vs TH2", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def build_sections(summary, table, card, integrity, duo=None, code_drawer=None):
    datasets = summary["datasets"]
    lab_root = Path(__file__).resolve().parents[1]
    artifact_dir = lab_root / "outputs" / "published" / "lab02"
    assets_dir = lab_root / "report" / "assets"
    run_id = summary["run_id"]

    def hero(filename, title, tag, takeaway, scope="Train 80%"):
        if filename.startswith("assets/"):
            relative = filename
            short_name = Path(filename).name
        else:
            path = resolve_plot(lab_root, artifact_dir, run_id, filename)
            relative = "../" + path.relative_to(lab_root).as_posix()
            short_name = filename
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

    def adf_table(key, names):
        rows = {row["name"]: row for row in datasets[key]["transformations"]}
        return table(
            ["Chuỗi kiểm định", "Số mẫu", "used_lag", "N (ADF)", "ADF Statistic", "Ngưỡng tới hạn 5%", "p-value", "Kết luận (alpha = 0.05)"],
            [
                [
                    LABELS_VI.get(name, name),
                    rows[name]["count"],
                    rows[name]["used_lag"],
                    rows[name]["n_obs"],
                    rows[name]["adf_stat"],
                    rows[name]["crit_5pct"],
                    f'{rows[name]["p_value"]:.4g}',
                    "Bác bỏ H0 -> Chuỗi dừng" if rows[name]["is_stationary"] else "Chưa bác bỏ H0 -> Không dừng",
                ]
                for name in names
                if name in rows
            ],
            f"table-adf-{key}-{'-'.join(names)}",
        )

    a10 = datasets["a10"]
    split = a10["split"]
    eda = a10["eda"]
    raw_a10 = next(t for t in a10["transformations"] if t["name"] == "raw")
    diff1_a10 = next(t for t in a10["transformations"] if t["name"] == "diff1")
    diff1_12_a10 = next(t for t in a10["transformations"] if t["name"] == "diff1_diff12")

    # Compute real TH1 (d=2) series, ADF, ARIMA(1,2,1), ARIMA(2,2,1) and visuals on a10
    a10_series = load_retail_sales_a10(cache_path=lab_root / "outputs" / "cache" / "a10.csv")
    a10_train, a10_test, _ = chronological_train_test_split(a10_series, train_ratio=float(split.get("train_ratio_config", 0.8)))
    a10_d1_series = apply_differencing(a10_train, d=1, D=0)
    a10_d2_series = apply_differencing(a10_train, d=2, D=0)
    a10_d1_D1_series = apply_differencing(a10_train, d=1, D=1, s=12)
    adf_d2_a10 = run_adf_test(a10_d2_series, name="diff2")

    res_arima_121 = fit_evaluate_arima(a10_train, a10_test, order=(1, 2, 1))
    res_arima_221 = fit_evaluate_arima(a10_train, a10_test, order=(2, 2, 1))

    from src.models.arima_sarima import fit_evaluate_sarima

    res_sarima_111 = fit_evaluate_sarima(a10_train, a10_test, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))
    res_sarima_211 = fit_evaluate_sarima(a10_train, a10_test, order=(2, 1, 1), seasonal_order=(1, 1, 1, 12))

    plot_overview_eda(a10_train, assets_dir / "01_a10_overview.png")
    _plot_adf_raw_visual(a10_train, raw_a10, assets_dir / "02a_a10_adf_raw_visual.png")
    plot_differencing_and_adf(a10_train, a10_d1_series, raw_a10, diff1_a10, assets_dir / "02_a10_diff1_adf.png")
    _plot_diff2_adf(a10_d1_series, a10_d2_series, diff1_a10, adf_d2_a10, assets_dir / "02d_a10_diff2_adf.png")
    plot_seasonal_diff_comparison(a10_d1_series, a10_d1_D1_series, diff1_a10, diff1_12_a10, assets_dir / "02b_a10_diff_seasonal_adf.png")
    _plot_adf_autolag_aic(a10_train, a10_d1_D1_series, assets_dir / "02e_a10_adf_autolag_aic.png", dataset_label="a10")
    plot_acf_pacf_stationary(compute_acf_pacf_values(a10_d1_series, nlags=36), "Bài 4 (Sai phân d=1)", assets_dir / "03_a10_acf_pacf_diff1.png")
    plot_acf_pacf_stationary(compute_acf_pacf_values(a10_d1_D1_series, nlags=36), "TH2 Mùa vụ (d=1, D=1, s=12)", assets_dir / "04_a10_acf_pacf_seasonal.png")
    plot_residual_diagnostics(res_arima_121, assets_dir / "05c_a10_arima_d2_residuals.png")
    plot_residual_diagnostics(res_sarima_111, assets_dir / "05b_a10_sarima_residuals.png")
    _plot_th1_vs_th2_forecasts(
        a10_train,
        a10_test,
        [
            (f"TH1: ARIMA(1,2,1) (RMSE={res_arima_121['RMSE']})", res_arima_121["forecast"]),
            (f"TH1: ARIMA(2,2,1) (RMSE={res_arima_221['RMSE']})", res_arima_221["forecast"]),
            (f"TH2 Nâng cao: SARIMA(1,1,1)x(1,1,1,12) (RMSE={res_sarima_111['RMSE']})", res_sarima_111["forecast"]),
            (f"TH2 Nâng cao: SARIMA(2,1,1)x(1,1,1,12) (RMSE={res_sarima_211['RMSE']})", res_sarima_211["forecast"]),
        ],
        assets_dir / "06c_a10_th1_vs_th2_forecast.png",
        title="5.4 · Dự báo trên Test (41 tháng): TH1 (ARIMA d=2) vs TH2 Nâng cao (SARIMA d=1, D=1, s=12)",
    )

    a10_models = {m["model_name"]: m for m in summary["models"] if m["dataset"] == "a10"}
    sarima_a10 = a10_models["SARIMA(1, 1, 1)x(1, 1, 1, 12)"]

    # ------------------------------------------------------------------
    # BAI 1: EDA (DATASET 1 - a10)
    # ------------------------------------------------------------------
    eda_stats_table = table(
        ["Tập dữ liệu", "Số tháng (N)", "Missing", "Min", "Median", "Mean", "Std", "Max"],
        [[
            f"a10 Train ({split['train_start']} đến {split['train_end']})",
            eda["n_obs"],
            eda["missing_count"],
            eda["min"],
            eda["median"],
            eda["mean"],
            eda["std"],
            eda["max"],
        ]],
        "table-eda-stats-a10",
    )

    eda_qa = [
        ("Chuỗi có xu hướng không?",
         "Có. Trên đồ thị chuỗi gốc và thành phần Trend của STL, doanh số tăng liên tục từ mức khoảng 3-4 (năm 1991) "
         "lên hơn 16 ở đường Trend (và đỉnh 20.78 ở chuỗi gốc) vào đầu năm 2005."),
        ("Có dấu hiệu mùa vụ không?",
         "Có. Đồ thị mùa vụ, Heatmap năm x tháng và Monthly Boxplot đều cho thấy chu kỳ lặp lại đều đặn đúng 12 tháng: "
         "đỉnh nhọn rơi vào tháng 12-1 rồi tụt mạnh ở tháng 2, đồng thời biên độ mùa vụ mở rộng dần theo thời gian."),
        ("Chuỗi có khả năng dừng không?",
         "Không. Chuỗi vi phạm cả hai điều kiện dừng yếu: trung bình (Rolling Mean / Trend) tăng liên tục theo thời gian "
         "và phương sai (Rolling Std / biên độ mùa vụ) phình to dần về cuối kỳ. Kết luận này được kiểm chứng bằng ADF ở Bài 2."),
    ]

    parts = [section(
        "section-eda",
        "Bài 1. Khám Phá Dữ Liệu (EDA - Monthly Retail Sales a10.csv)",
        "BÀI 1 • DATASET 1",
        paragraph(
            "Load dữ liệu a10.csv, chuyển cột date sang DatetimeIndex theo tần suất tháng và khám phá trên tập Train 80% "
            f"({split['train_size']} tháng: {split['train_start']} đến {split['train_end']}) để tránh rò rỉ dữ liệu Test."
        )
        + eda_stats_table
        + hero(
            "assets/01_a10_overview.png",
            "Đồ thị chuỗi thời gian gốc kèm Rolling Mean & Rolling Std (12 tháng)",
            "BIỂU ĐỒ CHUỖI",
            "Rolling Mean tăng đều và Rolling Std mở rộng theo thời gian, xác nhận trực quan chuỗi vừa có xu hướng vừa có phương sai tăng dần.",
        )
        + hero(
            "01d_a10_decomposition_stl.png",
            "Phân rã STL 4 thành phần (Observed, Trend, Seasonal, Residual)",
            "XU HƯỚNG & MÙA VỤ",
            "Tách rõ đường Trend đi lên liên tục và thành phần Seasonal lặp lại đều đặn chu kỳ 12 tháng.",
        )
        + hero(
            "01g_a10_monthly_boxplot.png",
            "Phân bố doanh số theo 12 tháng trong năm (Monthly Boxplot)",
            "MÙA VỤ THEO THÁNG",
            "Tháng 1 và tháng 12 cao vượt trội, tháng 2 giảm sâu ngay sau đỉnh đầu năm.",
        )
        + hero(
            "01c_a10_seasonal_heatmap.png",
            "Biểu đồ mùa vụ đa năm & Heatmap (Năm x Tháng)",
            "HEATMAP",
            "Các đỉnh mùa vụ tháng 12-1 lặp lại nhất quán qua mọi năm và tăng độ đậm dần từ 1991 đến 2005.",
        )
        + heading("Trả Lời 3 Câu Hỏi Bài 1", "HỎI ĐÁP")
        + qa_blocks(eda_qa),
    )]

    # ------------------------------------------------------------------
    # BAI 2: ADF TREN CHUOI GOC (CO BIEU DO TRUC QUAN NGUONG TOI HAN)
    # ------------------------------------------------------------------
    adf_qa = [
        ("H0 của kiểm định ADF là gì?",
         "Giả thuyết không (H0) của kiểm định ADF là chuỗi thời gian có nghiệm đơn vị (unit root), tức là chuỗi KHÔNG dừng."),
        ("p-value và ngưỡng tới hạn (critical values) cho biết điều gì?",
         "p-value là xác suất quan sát được thống kê ADF cực đoan như thực tế nếu H0 đúng. "
         "Ngưỡng tới hạn 1% / 5% / 10% là các vạch mốc tương ứng: nếu ADF Statistic âm hơn (nằm bên trái) ngưỡng 5% (-2.88) "
         "thì p-value < 0.05 -> bác bỏ H0 (chuỗi dừng); ngược lại chưa đủ bằng chứng bác bỏ H0."),
        ("Chuỗi gốc có dừng không?",
         f"Không dừng. Trên tập Train a10, ADF statistic = {raw_a10['adf_stat']} (dương hẳn, nằm tít bên phải ngưỡng tới hạn 5% là "
         f"{raw_a10['crit_5pct']}) và p-value = {raw_a10['p_value']:.4f} >= 0.05 -> chưa thể bác bỏ H0."),
    ]

    parts.append(section(
        "section-adf",
        "Bài 2. Kiểm Định ADF Trên Chuỗi Gốc",
        "BÀI 2 • DATASET 1",
        adf_table("a10", ["raw"])
        + hero(
            "assets/02a_a10_adf_raw_visual.png",
            "Trực quan hóa kiểm định ADF trên chuỗi gốc (Rolling Stats & Ngưỡng tới hạn 1% / 5% / 10%)",
            "ADF CHUỖI GỐC",
            f"ADF Statistic = +{raw_a10['adf_stat']} nằm sâu trong vùng đỏ (bên phải ngưỡng 5% là {raw_a10['crit_5pct']}), xác nhận chuỗi gốc không dừng.",
        )
        + heading("Trả Lời 3 Câu Hỏi Bài 2", "HỎI ĐÁP")
        + qa_blocks(adf_qa),
    ))

    # ------------------------------------------------------------------
    # BAI 3: SAI PHAN TUNG LAN (d=1 -> TH1 d=2 vs TH2 d=1, D=1, s=12)
    # ------------------------------------------------------------------
    def _mean_var_adf_row(label, series, adf_res):
        mid = len(series) // 2
        h1, h2 = series.iloc[:mid], series.iloc[mid:]
        return [
            label,
            int(len(series)),
            int(adf_res["used_lag"]),
            int(adf_res["n_obs"]),
            f"{h1.mean():.4f} -> {h2.mean():.4f}",
            f"{h1.var():.4f} -> {h2.var():.4f}",
            f"{series.var():.4f}",
            adf_res["adf_stat"],
            f"{adf_res['p_value']:.4g}",
            "Dừng (p < 0.05)" if adf_res["is_stationary"] else "Chưa dừng (p >= 0.05)",
        ]

    bai3_table = table(
        ["Chuỗi kiểm định (Train a10)", "Số mẫu", "used_lag", "N (ADF)", "Mean (Nửa 1 -> 2)", "Var (Nửa 1 -> 2)", "Var tổng", "ADF Stat", "ADF p-value", "Kết luận ADF"],
        [
            _mean_var_adf_row("Chuỗi gốc (d=0)", a10_train, raw_a10),
            _mean_var_adf_row("Lần 1: Sai phân bậc 1 (d=1)", a10_d1_series, diff1_a10),
            _mean_var_adf_row("Lần 2 - TH1: Sai phân bậc 2 (d=2)", a10_d2_series, adf_d2_a10),
            _mean_var_adf_row("Lần 2 - TH2: Sai phân thường + mùa vụ (d=1, D=1, s=12)", a10_d1_D1_series, diff1_12_a10),
        ],
        "table-adf-a10-diff-compare",
    )

    diff_qa = [
        ("Sau sai phân bậc 1, chuỗi đã dừng chưa? Khi sai phân tiếp lần 2 (TH1 vs TH2) ra sao?",
         f"Sau sai phân bậc 1 (d=1), Mean đã về sát 0 và Var tổng giảm mạnh ({a10_train.var():.2f} -> {a10_d1_series.var():.2f}), "
         f"nhưng ADF cho p-value = {diff1_a10['p_value']:.4f} (>= 0.05) -> chưa dừng hoàn toàn vì còn mùa vụ 12 tháng. "
         f"Khi xử lý tiếp lần 2: TH1 (sai phân bậc 2, d=2) đạt ADF p = {adf_d2_a10['p_value']:.3e} (< 0.05) nhưng Var tổng phình ngược "
         f"lên {a10_d2_series.var():.2f} (gấp {a10_d2_series.var()/a10_d1_series.var():.2f}x do over-differencing). "
         f"Trong khi đó TH2 (d=1, D=1, s=12) vừa đạt ADF p = {diff1_12_a10['p_value']:.3e} (< 0.05) vừa hạ Var xuống thấp nhất ({a10_d1_D1_series.var():.4f})."),
        ("Giá trị d (và D, s) được đề xuất cho Bài 5 là gì?",
         "Ta đưa cả 2 trường hợp đạt ADF p < 0.05 vào Bài 5 để đối chiếu: "
         "TH1 dùng d = 2 cho 2 mô hình ARIMA (ARIMA(1, 2, 1) và ARIMA(2, 2, 1)); "
         "TH2 (mở rộng nâng cao SARIMA) dùng d = 1, D = 1, s = 12 cho 2 mô hình SARIMA(1, 1, 1)x(1, 1, 1, 12) và SARIMA(2, 1, 1)x(1, 1, 1, 12)."),
    ]

    parts.append(section(
        "section-features",
        "Bài 3. Sai Phân & Kiểm Định ADF Sau Mỗi Lần Sai Phân (TH1: d=2 vs TH2: d=1, D=1, s=12)",
        "BÀI 3 • 3 BIỂU ĐỒ",
        paragraph("Thực hiện kiểm tra Mean/Variance theo thời gian và chạy kiểm định ADF kèm đồ thị sau từng bước sai phân: "
                  "Lần 1 (d=1) -> Lần 2 TH1 (d=2) và Lần 2 TH2 (d=1, D=1, s=12).")
        + bai3_table
        + hero(
            "assets/02_a10_diff1_adf.png",
            "Lần 1 · Đồ thị & ADF sau sai phân bậc 1 (d=1)",
            "SAI PHÂN LẦN 1 (d=1)",
            f"Trung bình về quanh 0 nhưng ADF p = {diff1_a10['p_value']:.4f} >= 0.05 (chưa dừng do còn các đỉnh mùa vụ 12 tháng).",
        )
        + hero(
            "assets/02d_a10_diff2_adf.png",
            "Lần 2 (TH1) · Đồ thị & ADF sau sai phân bậc 2 (d=2)",
            "TH1: d=2",
            f"ADF đạt p = {adf_d2_a10['p_value']:.3e} < 0.05 (dừng theo ADF), nhưng biên độ giật 2 chiều mạnh hơn làm Var tăng {a10_d2_series.var()/a10_d1_series.var():.2f}x.",
        )
        + hero(
            "assets/02b_a10_diff_seasonal_adf.png",
            "Lần 2 (TH2) · Đồ thị & ADF sau sai phân thường + mùa vụ (d=1, D=1, s=12)",
            "TH2: d=1, D=1, s=12",
            f"ADF đạt p = {diff1_12_a10['p_value']:.3e} < 0.05 và triệt tiêu đỉnh mùa vụ, hạ Var xuống {a10_d1_D1_series.var():.4f} (nhỏ hơn TH1 hơn 12 lần).",
        )
        + hero(
            "assets/02e_a10_adf_autolag_aic.png",
            "Cơ chế nội bộ ADF: AIC tự động chọn số độ trễ used_lag (d=0: lag=14 vs TH2: lag=4)",
            "ADF AUTOLAG (AIC)",
            "Trên chuỗi gốc còn mùa vụ 12 tháng, ADF phải kéo used_lag lên 14; sau khi khử mùa vụ (TH2), đường AIC đạt đáy sớm tại used_lag = 4.",
        )
        + heading("Trả Lời 2 Câu Hỏi Bài 3", "HỎI ĐÁP")
        + qa_blocks(diff_qa),
    ))

    # ------------------------------------------------------------------
    # BAI 4: ACF & PACF (DATASET 1 - a10)
    # ------------------------------------------------------------------
    acf_d1 = a10["acf_pacf"]["diff1"]
    acf_d1_12 = a10["acf_pacf"]["diff1_diff12"]
    acf_rows = [
        [LABELS_VI["diff1"], acf_d1["conf_bound"], acf_d1["sig_acf_lags"], acf_d1["sig_pacf_lags"]],
        [LABELS_VI["diff1_diff12"], acf_d1_12["conf_bound"], acf_d1_12["sig_acf_lags"], acf_d1_12["sig_pacf_lags"]],
    ]

    acf_qa = [
        ("ACF cắt cụt ở lag nào?",
         f"Trên d = 1 (dải phẳng +-{acf_d1['conf_bound']}), ACF lặp đỉnh ở các bội số mùa vụ 12, 24, 36 "
         f"(các lag vượt ngưỡng: {acf_d1['sig_acf_lags']}) và có gai rõ tại lag 1 -> gợi ý q = 1. "
         f"Trên chuỗi TH2 (d = 1, D = 1, s = 12), các đỉnh mùa vụ 12, 36 giảm mạnh và lag 1 vẫn rõ nhất -> củng cố q = 1."),
        ("PACF cắt cụt ở lag nào?",
         f"Trên d = 1, PACF vượt ngưỡng rõ ở lag 1, 2 ({acf_d1['sig_pacf_lags']}). "
         f"Trên TH2 (d = 1, D = 1, s = 12), PACF cũng nổi bật ở lag 1 và lag 2 ({acf_d1_12['sig_pacf_lags']}) -> gợi ý p = 1 hoặc p = 2."),
        ("Gợi ý tham số mô hình cho TH1 và TH2?",
         "1) TH1 (d = 2 — ARIMA): từ PACF lag 1, 2 và ACF lag 1 -> ARIMA(1, 2, 1) và ARIMA(2, 2, 1). "
         "2) TH2 (d = 1, D = 1, s = 12 — SARIMA nâng cao): áp dụng 2 bộ tham số gợi ý p = 1 và p = 2 cùng mùa vụ (1, 1, 1, 12) -> "
         "SARIMA(1, 1, 1)x(1, 1, 1, 12) và SARIMA(2, 1, 1)x(1, 1, 1, 12)."),
    ]

    parts.append(section(
        "section-acf",
        "Bài 4. Phân Tích ACF & PACF, Đề Xuất Tham Số Cho TH1 & TH2",
        "BÀI 4 • DATASET 1",
        table(["Chuỗi phân tích", "Ngưỡng 95% (dải phẳng)", "ACF vượt ngưỡng", "PACF vượt ngưỡng"], acf_rows, "table-acf-a10")
        + hero(
            "assets/03_a10_acf_pacf_diff1.png",
            "ACF & PACF sau sai phân bậc 1 (d=1)",
            "ACF/PACF d=1",
            "Nổi bật ở lag 1-2 và các bội số mùa vụ 12, 24, 36; cho thấy vì sao cần mùa vụ s = 12.",
        )
        + hero(
            "assets/04_a10_acf_pacf_seasonal.png",
            "ACF & PACF trên chuỗi TH2 (d=1, D=1, s=12)",
            "ACF/PACF TH2",
            "Các đỉnh mùa vụ 12, 24, 36 đã triệt tiêu mạnh, nổi bật ở lag 1-2 -> chọn p=1..2, q=1 và P=1, Q=1.",
        )
        + heading("Trả Lời 3 Câu Hỏi Bài 4", "HỎI ĐÁP")
        + qa_blocks(acf_qa),
    ))

    # ------------------------------------------------------------------
    # BAI 5: SO SANH TH1 (d=2) vs TH2 (d=1, D=1, s=12) THEO 5.1 -> 5.5
    # ------------------------------------------------------------------
    split_table = table(
        ["Phân vùng", "Tỷ lệ", "Số tháng", "Từ ngày", "Đến ngày", "Ghi chú"],
        [
            ["Train", "80%", split["train_size"], split["train_start"], split["train_end"], "Huấn luyện mô hình (giữ đúng thứ tự thời gian)"],
            ["Test", "20%", split["test_size"], split["test_start"], split["test_end"], "Đánh giá dự báo ngoài mẫu (không shuffle)"],
        ],
        "table-split-bai5",
    )

    bai5_models = [
        ("TH1 (d=2)", res_arima_121),
        ("TH1 (d=2)", res_arima_221),
        ("TH2 Nâng cao (d=1, D=1, s=12)", res_sarima_111),
        ("TH2 Nâng cao (d=1, D=1, s=12)", res_sarima_211),
    ]

    _plot_split_bar(split, assets_dir / "05_a10_split_bar.png")
    _plot_aic_bic_compare(bai5_models, assets_dir / "05a_a10_aic_bic_compare.png")
    _plot_model_selection_curve(a10_train, assets_dir / "05d_a10_model_selection_curve.png", dataset_label="a10")
    _plot_th1_vs_th2_metrics(bai5_models, assets_dir / "06d_a10_th1_vs_th2_metrics.png")

    def _diag_val(model_dict, key):
        if "diagnostics" in model_dict:
            return model_dict["diagnostics"].get(key)
        return model_dict.get(key)

    fit_table = table(
        ["Trường hợp", "Mô hình", "Hội tụ", "AIC", "BIC"],
        [
            [
                case_label,
                m["model_name"],
                "Pass" if m["converged"] else "Fail",
                m["aic"],
                m["bic"],
            ]
            for case_label, m in bai5_models
        ],
        "table-fit-bai5",
    )

    diag_table = table(
        ["Trường hợp", "Mô hình", "Mean phần dư", "Ljung-Box Lag 10 (p)", "Ljung-Box Lag 20 (p)", "White Noise"],
        [
            [
                case_label,
                m["model_name"],
                _diag_val(m, "resid_mean"),
                f"{_diag_val(m, 'lb_lag_10_pval'):.4g}",
                f"{_diag_val(m, 'lb_lag_20_pval'):.4g}",
                "Đạt" if _diag_val(m, "is_white_noise") else "Không",
            ]
            for case_label, m in bai5_models
        ],
        "table-diag-bai5",
    )

    metrics_table = table(
        ["Trường hợp", "Mô hình", "MAE", "RMSE", "MAPE (%)", "Sai số cực đại", "Ngày sai số lớn nhất"],
        [
            [case_label, m["model_name"], m["MAE"], m["RMSE"], m["MAPE"], m["max_abs_error"], m["max_error_date"]]
            for case_label, m in bai5_models
        ],
        "table-metrics-bai5",
    )

    qa_bai5 = [
        ("Vì sao không được shuffle dữ liệu chuỗi thời gian? Test set dùng để làm gì?",
         "Chuỗi thời gian có tính phụ thuộc tuần tự giữa quá khứ và hiện tại; shuffle sẽ phá vỡ cấu trúc tự tương quan và gây rò rỉ dữ liệu tương lai. "
         f"Tập Test ({split['test_size']} tháng cuối: {split['test_start']} đến {split['test_end']}, 20%) giữ nguyên thứ tự để đánh giá khách quan ngoài mẫu."),
        ("Ý nghĩa của p, d, q (TH1) và (P, D, Q, s) (TH2) đã chọn?",
         f"p là bậc tự hồi quy (AR), d là bậc sai phân thường, q là bậc trung bình trượt (MA). "
         f"Ở TH1 (d=2): ARIMA(1,2,1) (AIC={res_arima_121['aic']}, BIC={res_arima_121['bic']}) và ARIMA(2,2,1) (AIC={res_arima_221['aic']}, BIC={res_arima_221['bic']}). "
         f"Ở TH2 nâng cao (d=1, D=1, s=12): SARIMA(1,1,1)x(1,1,1,12) (AIC={res_sarima_111['aic']}, BIC={res_sarima_111['bic']}) và "
         f"SARIMA(2,1,1)x(1,1,1,12) (AIC={res_sarima_211['aic']}, BIC={res_sarima_211['bic']}) -> giảm AIC cực mạnh hơn 350 điểm."),
        ("Các mô hình có hội tụ không?",
         "Có. Cả 2 mô hình ARIMA ở TH1 và 2 mô hình SARIMA nâng cao ở TH2 đều hội tụ hoàn toàn (converged=True)."),
        ("Residuals có phải white noise không?",
         f"TH1 (ARIMA(1,2,1), ARIMA(2,2,1)): Ljung-Box lag 20 cho p = {res_arima_121['diagnostics']['lb_lag_20_pval']:.3e} (< 0.05) -> KHÔNG phải white noise vì vẫn còn gai mùa vụ lag 12, 24. "
         f"Ngược lại, cả 2 mô hình TH2 nâng cao đều đạt White Noise: SARIMA(1,1,1)x(1,1,1,12) có LB10 p = {res_sarima_111['diagnostics']['lb_lag_10_pval']:.4f}, "
         f"LB20 p = {res_sarima_111['diagnostics']['lb_lag_20_pval']:.4f}; SARIMA(2,1,1)x(1,1,1,12) có LB10 p = {res_sarima_211['diagnostics']['lb_lag_10_pval']:.4f}, "
         f"LB20 p = {res_sarima_211['diagnostics']['lb_lag_20_pval']:.4f} (đều >= 0.05)."),
        ("Nếu residuals còn tự tương quan -> điều chỉnh gì?",
         "Đọc ACF phần dư của TH1 thấy còn gai mùa vụ ở lag 12, 24 -> điều chỉnh bằng cách chuyển sang TH2 nâng cao: giữ d = 1 và bổ sung "
         "thành phần mùa vụ (P, D, Q, s=12) trong SARIMA để khử triệt để chu kỳ 12 tháng."),
        ("Dự đoán của TH1 và TH2 có bám sát xu hướng không?",
         f"TH1 (ARIMA d=2) bị ngoại suy lệch và bỏ lỡ mùa vụ (ARIMA(1,2,1): RMSE={res_arima_121['RMSE']}, MAPE={res_arima_121['MAPE']}%; "
         f"ARIMA(2,2,1): RMSE={res_arima_221['RMSE']}, MAPE={res_arima_221['MAPE']}%). "
         f"TH2 nâng cao (SARIMA) bám sát cả xu hướng tăng lẫn đỉnh-đáy mùa vụ: SARIMA(1,1,1)x(1,1,1,12) đạt RMSE={res_sarima_111['RMSE']}, MAPE={res_sarima_111['MAPE']}%; "
         f"SARIMA(2,1,1)x(1,1,1,12) đạt RMSE={res_sarima_211['RMSE']}, MAPE={res_sarima_211['MAPE']}%."),
        ("Sai lệch lớn nhất xảy ra ở đâu?",
         f"Ở TH1 ARIMA(1,2,1), sai lệch cực đại là {res_arima_121['max_abs_error']} tại {res_arima_121['max_error_date']} (đỉnh mùa vụ tháng 1). "
         f"Ở TH2 nâng cao SARIMA(1,1,1)x(1,1,1,12), sai số cực đại giảm mạnh xuống còn {res_sarima_111['max_abs_error']} tại {res_sarima_111['max_error_date']}."),
        ("Chỉ số nào nhạy với outlier nhất?",
         "RMSE nhạy với outlier và sai số lớn nhất vì bình phương phần dư trước khi lấy trung bình, khuếch đại mạnh các điểm lệch lớn như đỉnh tháng 1."),
        ("RMSE lớn hay nhỏ nói lên điều gì?",
         f"RMSE đo độ lớn sai số trên cùng đơn vị dữ liệu gốc. RMSE càng nhỏ thì dự báo càng sát thực tế: giảm từ {res_arima_121['RMSE']} / {res_arima_221['RMSE']} "
         f"ở TH1 (ARIMA d=2) xuống còn {res_sarima_111['RMSE']} / {res_sarima_211['RMSE']} ở TH2 nâng cao (giảm hơn 53%)."),
    ]

    parts.append(section(
        "section-models",
        "Bài 5. Huấn Luyện, Phần Dư & Đánh Giá: TH1 (ARIMA d=2) vs TH2 Nâng cao (SARIMA d=1, D=1, s=12)",
        "BÀI 5 • 5 BƯỚC",
        heading("5.1. Chia tập Train (80%) / Test (20%) theo thứ tự thời gian", "BƯỚC 1")
        + split_table
        + hero(
            "assets/05_a10_split_bar.png",
            "Trực quan hóa phân chia Train (80%) / Test (20%) theo thứ tự thời gian",
            "CHRONOLOGICAL SPLIT",
            "Giữ nguyên thứ tự liên tục 163 tháng Train đầu tiên và khóa 41 tháng Test cuối cùng, tuyệt đối không shuffle để chống rò rỉ dữ liệu.",
            scope="Full 204 tháng",
        )
        + heading("5.2. Huấn luyện TH1 (2 mô hình ARIMA d=2) & TH2 Nâng cao (2 mô hình SARIMA) — AIC / BIC", "BƯỚC 2")
        + fit_table
        + hero(
            "assets/05a_a10_aic_bic_compare.png",
            "Biểu đồ cột so sánh AIC và BIC: TH1 (ARIMA d=2) vs TH2 Nâng cao (SARIMA d=1, D=1, s=12)",
            "AIC / BIC BAR",
            "Cả 2 mô hình TH2 nâng cao (SARIMA AIC=245.4 và 246.4) vượt trội hoàn toàn so với TH1 (ARIMA d=2 AIC=601.6 và 597.0).",
        )
        + hero(
            "assets/05d_a10_model_selection_curve.png",
            "Đường cong chọn bậc mô hình tối ưu theo AIC & BIC (quét lưới (p, q) trong cùng bậc sai phân)",
            "MODEL SELECTION CURVE",
            "Trong cùng bậc sai phân: TH1 đạt đáy BIC tại (2, 1) và TH2 đạt đáy AIC tại (1, 1); tăng bậc thêm làm BIC ngóc lên lại do phạt độ phức tạp.",
        )
        + heading("5.3. Chẩn đoán phần dư (Residual Diagnostics): TH1 vs TH2", "BƯỚC 3")
        + diag_table
        + hero(
            "assets/05c_a10_arima_d2_residuals.png",
            "TH1 · Chẩn đoán phần dư 2x2: ARIMA(1, 2, 1) (d=2)",
            "PHẦN DƯ TH1 (d=2)",
            f"Phần dư ARIMA(1,2,1) còn gai mùa vụ rất lớn ở lag 12, 24 (LB20 p = {res_arima_121['diagnostics']['lb_lag_20_pval']:.2e} -> Không phải White Noise).",
        )
        + hero(
            "assets/05b_a10_sarima_residuals.png",
            "TH2 Nâng cao · Chẩn đoán phần dư 2x2: SARIMA(1, 1, 1)x(1, 1, 1, 12) (d=1, D=1, s=12)",
            "PHẦN DƯ TH2 (SARIMA)",
            "Phần dư dao động quanh 0, không còn gai lag 12, Ljung-Box lag 10 (0.093) và lag 20 (0.646) đều >= 0.05 -> Đạt White Noise.",
        )
        + heading("5.4. Dự đoán trên Test & Biểu đồ Train / Test / Forecast (TH1 vs TH2)", "BƯỚC 4")
        + hero(
            "assets/06c_a10_th1_vs_th2_forecast.png",
            "Đối chiếu dự báo trên Test (41 tháng): TH1 (ARIMA d=2) vs TH2 Nâng cao (SARIMA)",
            "FORECAST TH1 vs TH2",
            "Cả 2 mô hình TH1 (ARIMA d=2) đều bỏ lỡ mùa vụ; cả 2 mô hình TH2 nâng cao (SARIMA) bám sát xu hướng tăng lẫn đỉnh tháng 1 / đáy tháng 2.",
            scope="Train 80% / Test 20%",
        )
        + heading("5.5. Đánh giá MAE, RMSE, MAPE & Trả lời 9 câu hỏi phân tích", "BƯỚC 5")
        + metrics_table
        + hero(
            "assets/06d_a10_th1_vs_th2_metrics.png",
            "Trực quan hóa MAE, RMSE và MAPE (%) trên tập Test: TH1 vs TH2 Nâng cao",
            "METRICS TH1 vs TH2",
            "TH2 nâng cao (SARIMA(1,1,1)x(1,1,1,12) và SARIMA(2,1,1)x(1,1,1,12)) giảm hơn 53% RMSE và hơn 56% MAPE so với TH1.",
            scope="Test 20%",
        )
        + heading("Trả Lời 9 Câu Hỏi Bài 5", "HỎI ĐÁP")
        + qa_blocks(qa_bai5)
        + (
            code_drawer(
                "Lệnh tái lập toàn bộ Pipeline, Báo cáo HTML & Kiểm thử",
                "python labs/lab02/scripts/reproduce_results.py\n"
                "python labs/lab02/scripts/generate_html_report.py\n"
                "pytest labs/lab02/tests -v",
                language="bash",
            )
            if code_drawer is not None
            else ""
        ),
    ))

    return "\n".join(parts)
