# Plan & Progress Tracking — lab01 (Tài liệu Tổng hợp Tiến độ để Viết Report PDF)

## 1. Confirmed (Đã Chốt)

| ID | Quyết định | Tiến độ |
|---|---|---|
| C01 | Đặc tả đầy đủ Lab 1 (`DESCRIPTION.md`, `DEFINE.md`, `DESIGN.md`, `CONSTRAINTS.md`, `walkthrough.md`) | Hoàn tất |
| C02 | Tham số chuẩn (`seed=42`, `max_lags=40`, `rolling_window=12`, `seasonal_period=12`, `white_noise_n=1000`, `zscore=3.0`, `iqr=1.5`) | Đã chốt & thực thi |
| C03 | Triển khai Clean Architecture L0–L4 (`loader`, `quality`, `autocorr`, `decomposition`, `outliers`, `summary`, `plots`, `pipeline`) | Hoàn tất (`16/16` tests pass) |
| C04 | Notebook Dual-Mode (`MODE="view" \| "prepare"`) kèm giải thích Tiếng Việt có dấu & 12 Q&A | Hoàn tất & đã chạy có output |
| C05 | HTML Report full-width 1 cột Tiếng Việt có dấu (`report/index.html`) kèm 11 biểu đồ đầy đủ legend & 12 Q&A | Hoàn tất |

---

## 2. Tổng hợp 11 Biểu đồ Evidence (Dùng cho Report PDF)

| STT | File trong `outputs/published/lab01/plots/` | Bài tập | Ý nghĩa chính |
|---|---|---|---|
| 1 | `00_dataset_distribution_summary.png` | Bài 1 | Histogram + KDE & Boxplot: phân phối lệch phải (`Mean=280.3 > Median=265.5`), chuỗi gốc sạch không có outlier |
| 2 | `01_airpassengers_overview.png` | Bài 1 | Line chart 144 tháng (1949–1960): Trend tăng dài hạn + biên độ mùa vụ mở rộng dần |
| 3 | `02_acf_pacf_airpassengers.png` | Bài 1 | 40/40 lags ACF vượt ngưỡng 95% (`lag 1 = 0.948`, `lag 12 = 0.760`) |
| 4 | `02b_lag_scatter_plot.png` | Bài 1 | Lag Plot: `y(t)` vs `y(t-1)` (`r = 0.960`) và `y(t-12)` (`r = 0.991`) |
| 5 | `03_white_noise_vs_airpassengers_acf.png` | Bài 2 | White Noise (`1/40 = 2.5%` vượt ngưỡng) vs AirPassengers (`40/40 = 100%` vượt ngưỡng) |
| 6 | `04_decomposition_stl.png` | Bài 3 | STL Decomposition: Trend `122.55 -> 500.71`, Seasonal biên độ `250.86`, Residual `std=6.92` |
| 7 | `04b_decomposition_classical.png` | Bài 3 | Classical Multiplicative: Residual dao động quanh `1.0004` |
| 8 | `04c_residual_acf_comparison.png` | Bài 3 | ACF phần dư STL (`16.7%` vượt ngưỡng) sạch hơn rõ rệt so với Classical (`62.5%` vượt ngưỡng) |
| 9 | `05_data_quality_missing_outliers.png` | Bài 4 | Chèn 8 NaN & 3 Outliers -> `ffill` & `interpolate` khôi phục `0` NaN; Z-score/IQR bắt `3/3` outliers |
| 10 | `06_rolling_mean_std.png` | Bài 5 | Rolling Mean & Std (`window=12`) cùng tăng -> chứng minh chuỗi không dừng (non-stationary) |
| 11 | `07_seasonal_monthly_plot.png` & `08_seasonality_heatmap.png` | Bài 5 | Đỉnh mùa vụ ổn định vào tháng 7–8, đáy vào tháng 11; tăng đều từ 1949 đến 1960 |

---

## 3. Nhật ký Milestone & Kiểm chứng

### Milestone M2 (Polish Visualization, Full-Width HTML & 12 Q&A) — 2026-12-13
- **Phạm vi:** Thêm 2 biểu đồ (`02b_lag_scatter_plot.png`, `04c_residual_acf_comparison.png`) và biểu đồ phân phối Phần 1 (`00_dataset_distribution_summary.png`), nâng cấp HTML sang full-width 1 cột Tiếng Việt có dấu, bổ sung 12 Q&A vào Notebook/HTML/`walkthrough.md`.
- **Run chuẩn:** `run_20261213T065158Z` (16 file evidence trong `outputs/published/lab01/`).
- **Kiểm chứng:** `pytest tests/ -q` (**3 passed**), `pytest labs/lab01/tests/ -q` (**16 passed**).

### Milestone M1 (Lab 1 Core Implementation, Notebook & HTML Report) — 2026-12-13
- **Phạm vi:** Hoàn thiện `src/datasets/`, `src/models/`, `src/predict/`, `src/evaluation/`, `notebooks/lab01_eda.ipynb`, `report/index.html`.
- **Kiểm chứng:** `pytest labs/lab01/tests/ -q` (**16 passed**).

### Milestone M0 (Bootstrap & Full Spec Breakdown) — 2026-12-13
- **Phạm vi:** Hoàn thiện đặc tả `DEFINE.md`, `DESIGN.md` và `walkthrough.md` Section 1 trên nhánh `lab1`.
