# Plan & Progress Tracking — lab01 (Hồ sơ Tiến độ & Thảo luận để Viết Report PDF)

## 1. Mục đích Tài liệu
Tài liệu này lưu trữ toàn bộ quyết định đã chốt (`Confirmed`), nhật ký thảo luận kỹ thuật (`Discussion Log`), bản đồ artifact đầy đủ và lịch sử các Milestone (`M0`–`M4`) của Lab 1 để làm nguồn đối chiếu chính xác khi viết **Report PDF**.

---

## 2. Confirmed (Các Quyết định Đã Chốt)

| ID | Quyết định | Trạng thái | Nguồn kiểm chứng |
|---|---|---|---|
| C01 | Khởi tạo Lab 1 theo Clean Architecture L0–L4 (`loader`, `quality`, `autocorr`, `decomposition`, `outliers`, `summary`, `plots`, `pipeline`) | Hoàn tất | `src/`, `docs/DESIGN.md` |
| C02 | Tham số chuẩn (`seed=42`, `max_lags=40`, `rolling_window=12`, `seasonal_period=12`, `white_noise_n=1000`, `zscore=3.0`, `iqr=1.5`) | Đã chốt & chạy | `config/default_config.yaml` |
| C03 | Chuỗi `AirPassengers` có tần suất tháng (`freq="MS"`, 144 quan sát 1949–1960) -> `1 lag = 1 tháng`, `lag 12 = 12 tháng` | Đã xác minh | `summary.json` (`head`, `index_type`) |
| C04 | Dùng `bartlett_confint=False` trong `plot_acf()` khi kiểm định White Noise / Residual để dải tin cậy phẳng (`+/-1.96/sqrt(N)`) khớp số liệu | Đã áp dụng | `src/evaluation/plots.py` |
| C05 | Bài 4 thực hiện theo thứ tự: Giả lập NaN & Outliers -> `isna().sum()` -> **Phát hiện Outlier bằng IQR trước** -> Xử lý Missing (`ffill`, `interpolate`) -> Vẽ Trước & Sau | Đã áp dụng | `src/evaluation/pipeline.py` |
| C06 | Tách gọn Bài 1 đúng đề bài (`head`, `info`, `plot`, `ACF/PACF`, 3 câu kết luận); đẩy biểu đồ mở rộng (`00_dataset_distribution_summary.png`, `02b_lag_scatter_plot.png`) xuống Phụ lục | Đã áp dụng | `report/index.html`, `lab01_eda.ipynb` |
| C07 | Quy tắc Git: Chỉ sửa & kiểm thử local; không tự ý `git commit` / `git push` khi chưa có yêu cầu | Đang tuân thủ | Workflow |

---

## 3. Nhật ký Thảo luận Kỹ thuật (Discussion Log — Dùng cho Phân tích Report PDF)

1. **Giải thích đơn vị Lag (12 tháng vs 12 ngày):**
   - Vì `AirPassengers` ghi nhận theo từng tháng (`1949-01-01`, `1949-02-01`...), 1 bước lag tương ứng 1 tháng. Do đó các đỉnh ACF tại lag `12, 24, 36` và gai PACF tại lag `12–13` biểu thị **chu kỳ mùa vụ 12 tháng (1 năm)**.
2. **Dải phẳng White Noise vs Dải phễu Bartlett trên ACF:**
   - Dải phẳng (`bartlett_confint=False`, $\pm 1.96/\sqrt{N}$) dùng để kiểm định giả thuyết White Noise ($N=1000 \rightarrow \pm 0.062$; $N=144 \rightarrow \pm 0.163$). Với dải này, `AirPassengers` vượt ngưỡng `40/40` lags, còn White Noise chỉ vượt `1/40` (`2.5%`).
   - Dải hình cái phễu (`bartlett_confint=True`) cộng dồn bình phương ACF của các lag trước theo công thức Bartlett ($\pm 1.96\sqrt{(1+2\sum_{i=1}^{k-1}\hat{\rho}_i^2)/N}$), dùng khi xác định bậc $MA(q)$ ở Lab 2.
3. **Vai trò bổ trợ của PACF và ACF:**
   - **PACF** (khử tương quan bắc cầu trung gian) dùng để chọn số bước quá khứ $p$ của `AR(p)` (`lag 1–2` và `lag 12–13`).
   - **ACF** dùng để: (a) kiểm tra White Noise & Residual; (b) nhận diện Trend / tính không dừng (giảm chậm); (c) nhận diện chu kỳ mùa vụ (`lag 12, 24, 36`); (d) chọn bậc $q$ của `MA(q)`.
4. **Phân biệt `Residual` và `White Noise`:**
   - `Residual` là phần sai số còn lại sau khi tách cấu trúc (`Observed - Trend - Seasonal`) hoặc sau dự báo (`y - y_hat`). `White Noise` là tiêu chuẩn đích để kiểm tra xem `Residual` đã sạch quy luật hay chưa.
   - `STL` (`robust=True`) tách sạch hơn `Classical Multiplicative` (`16.7%` vs `62.5%` lags ACF phần dư vượt ngưỡng 95%) vì thành phần mùa vụ của STL thích ứng được biên độ phình to theo Trend.
5. **Chất lượng dữ liệu gốc & Thứ tự xử lý Bài 4:**
   - Chuỗi gốc `AirPassengers` có `0` NaN và `0` outlier (`Max = 622 < ngưỡng trên IQR chuỗi gốc = 631.25`). Sau khi chèn 3 outlier `> 850`, ngưỡng trên IQR của chuỗi đã chèn lỗi là `633.9`. Histogram có trục Y là số lượng tháng (trên tổng 144 tháng), ép về số nguyên (`MaxNLocator(integer=True)`).
   - Ở Bài 4, sau khi chèn `8` NaN và `3` outlier giả lập, ta **phát hiện outlier bằng IQR (1.5x) trước** (`detect_outliers_iqr(corrupted)` hoạt động trực tiếp trên chuỗi có `NaN` nhờ `.dropna()`), rồi mới điền khuyết bằng `ffill` và `interpolate` để không làm nhiễu hoặc lan truyền sai số từ các điểm khuyết/ngoại lai.

---

## 4. Danh mục Toàn bộ Artifacts (Dùng để Trích dẫn & Chèn ảnh vào Report PDF)

- **Báo cáo HTML trực quan (full-width Tiếng Việt):** `labs/lab01/report/index.html`
- **Notebook Dual-Mode đã chạy có output:** `labs/lab01/notebooks/lab01_eda.ipynb`
- **Số liệu JSON tổng hợp:** `labs/lab01/outputs/published/lab01/metrics/summary.json`
- **Metadata tái lập:** `labs/lab01/outputs/published/lab01/{config.yaml, environment_snapshot.json, provenance.json}` & `outputs/published/manifest.json`
- **16 Biểu đồ PNG trong `labs/lab01/outputs/published/lab01/plots/`:**
  1. `01_airpassengers_overview.png` — Bài 1: Line chart 144 tháng
  2. `02_acf_pacf_airpassengers.png` — Bài 1: ACF & PACF 40 lags
  3. `03a_white_noise_series.png` — Bài 2: Chuỗi White Noise 1000 điểm
  4. `03_white_noise_vs_airpassengers_acf.png` — Bài 2: So sánh ACF White Noise vs AirPassengers (dải phẳng 95%)
  5. `04_decomposition_stl.png` — Bài 3: Phân rã STL 4 thành phần (cỡ lớn)
  6. `04b_decomposition_classical.png` — Bài 3: Phân rã Classical Multiplicative 4 thành phần (cỡ lớn)
  7. `04c_residual_acf_comparison.png` — Bài 3: Kiểm tra ACF phần dư STL vs Classical
  8. `05a_missing_injected_check.png` — Bài 4.1–4.2: Chuỗi chèn 8 NaN & kiểm tra `isna().sum()`
  9. `05c_outlier_detection_methods.png` — Bài 4.3: Phát hiện Outlier bằng IQR trước khi xử lý missing (đối chiếu Rolling & Z-score)
  10. `05b_missing_imputation_compare.png` — Bài 4.4: Xử lý Missing bằng Forward-Fill vs Interpolation
  11. `05_data_quality_missing_outliers.png` — Bài 4.5: Tổng hợp Trước và Sau khi xử lý
  12. `06_rolling_mean_std.png` — Bài 5: Rolling Mean & Rolling Std (`window=12`)
  13. `07_seasonal_monthly_plot.png` — Bài 5: Seasonal Plot theo tháng
  14. `08_seasonality_heatmap.png` — Bài 5: Heatmap Mùa vụ (`Tháng x Năm`)
  15. `00_dataset_distribution_summary.png` — Phụ lục: Histogram + KDE (trục Y nguyên) & Boxplot
  16. `02b_lag_scatter_plot.png` — Phụ lục: Lag Plot `y(t)` vs `y(t-1)` & `y(t-12)`

---

## 5. Nhật ký Milestone (M0 – M4)

- **Milestone M4 (IQR-First Ex4, Full Documentation & Artifacts Map) — 2026-12-15:** Đổi thứ tự Bài 4 sang phát hiện outlier bằng IQR trước rồi mới xử lý missing; phóng to 2 biểu đồ 4 thành phần; hoàn thiện `docs/DESCRIPTION.md`, `docs/plan-progress.status.md` và `docs/walkthrough.md` kèm đầy đủ đường dẫn artifact để viết Report PDF.
- **Milestone M3 (Ex1 Cleanup, White Noise Plot & Ex2/Ex3 Conclusions) — 2026-12-15:** Thêm `head(6)`, `info()`, 3 câu kết luận Bài 1, `bartlett_confint=False`, `03a_white_noise_series.png`, 5 dòng Bài 2, kết luận & ACF Residual Bài 3; đẩy biểu đồ mở rộng xuống Phụ lục.
- **Milestone M2 (Full-Width HTML & 12 Q&A) — 2026-12-13:** Chuyển HTML sang 1 cột full-width Tiếng Việt có dấu, bổ sung 12 Q&A.
- **Milestone M1 (Core L0–L4 Implementation) — 2026-12-13:** Hoàn thiện mã nguồn `src/`, 16/16 PyTest, Notebook Dual-Mode và HTML Report.
- **Milestone M0 (Bootstrap & Spec) — 2026-12-13:** Hoàn thiện `docs/DEFINE.md`, `docs/DESIGN.md` và `docs/walkthrough.md` Section 1 trên nhánh `lab1`.
