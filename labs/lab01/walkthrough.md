# Walkthrough — Lab 1: Khám phá, ACF/PACF, White Noise, Decomposition & Chất lượng Dữ liệu

---

## Section 1 — Spec & Baseline Setup (Mục 1.0)

### 1.0. Tóm tắt Hiểu đề & Hợp đồng Thực thi
- **Bài toán:** Thực hành 6 bài tập phân tích cấu trúc chuỗi thời gian và kiểm định chất lượng dữ liệu trước khi mô hình hóa dự báo:
  1. Tính và phân tích ACF/PACF đến 40 lags.
  2. Sinh 1000 điểm White Noise, kiểm tra ngưỡng tin cậy 95% và so sánh với AirPassengers.
  3. Phân rã chuỗi thời gian theo tháng (`STL` và `Classical Decomposition`) thành 4 thành phần: Observed, Trend, Seasonal, Residual.
  4. Kiểm tra và xử lý chất lượng dữ liệu (missing values bằng `ffill` & `interpolate`; phát hiện outliers bằng Rolling mean/std, Z-score, IQR).
  5. Trực quan hóa toàn diện: Line chart, Rolling mean/std (`window=12`), Seasonal plot theo tháng, Heatmap `month x year`.
  6. Viết báo cáo 7 mục đánh giá dữ liệu có phù hợp để dự báo hay không.
- **Dữ liệu & Tham số chuẩn (`config/default_config.yaml`):**
  - `AirPassengers`: 144 quan sát theo tháng (1949–1960), `DatetimeIndex` tăng dần.
  - `Synthetic White Noise`: `N = 1000`, phân phối $\mathcal{N}(0, 1)$, `seed = 42`.
  - Tham số phân tích: `max_lags = 40`, `rolling_window = 12`, `seasonal_period = 12`, `confidence_alpha = 0.05`, `zscore_threshold = 3.0`, `iqr_multiplier = 1.5`.
- **Kiến trúc triển khai (`src/` L0–L4):**
  - `L1`: `src/datasets/loader.py`, `src/datasets/quality.py`
  - `L2`: `src/models/autocorr.py`, `src/models/decomposition.py`, `src/models/outliers.py`
  - `L3`: `src/predict/summary.py`
  - `L4`: `src/evaluation/plots.py`, `src/evaluation/pipeline.py`
- **Mốc Baseline & Ngưỡng chấp nhận:**
  - White Noise (`N=1000`): Tỷ lệ lag từ 1..40 vượt ngưỡng 95% ($\pm 1.96/\sqrt{1000} \approx \pm 0.062$) xấp xỉ $\le 5\%$.
  - AirPassengers: Tồn tại tự tương quan mạnh ở lag 1 và các lag mùa vụ bội số 12.
  - Data Quality: Sau xử lý `ffill` và `interpolate`, `isna().sum() == 0`.
  - Kiểm thử: Toàn bộ unit/integration test (`T1`–`T5`) pass 100%, 0 emoji.

---

## Section 2 — Methods & Experiment Changelog

*(Sẽ cập nhật chi tiết phương pháp, thông số từng lần chạy trong `outputs/runs/<run_id>/`, số liệu từ `summary.json` và diễn giải từng biểu đồ `.png` tại đây sau khi triển khai `T1`–`T6`.)*

---

## Section 3 — Results, Diagnostics & Final Technical Report

*(Sẽ trình bày đầy đủ 7 mục báo cáo của Bài tập 6: Mô tả dataset, Kiểm tra ACF/PACF, Kiểm tra White Noise, Phân rã chuỗi, Vấn đề chất lượng dữ liệu, Ý nghĩa trực quan hóa, và Kết luận khả năng dự báo.)*
