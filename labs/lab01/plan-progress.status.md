# Plan & Progress Tracking — lab01

## 1. Confirmed (Đã Chốt)

| ID | Quyết định | Tiến độ |
|---|---|---|
| C01 | Đặc tả đầy đủ Lab 1 (`DESCRIPTION.md`, `DEFINE.md`, `DESIGN.md`, `CONSTRAINTS.md`, `walkthrough.md` Section 1) | Hoàn tất |
| C02 | Tham số chuẩn trong `config/default_config.yaml`: `seed=42`, `max_lags=40`, `rolling_window=12`, `seasonal_period=12`, `white_noise_n=1000`, `zscore_threshold=3.0`, `iqr_multiplier=1.5` | Đã chốt |
| C03 | Kế hoạch Breakdown 6 Task nguyên tử (`T1`–`T6`) theo Clean Architecture L0–L4 và TDD | Đã chốt, sẵn sàng code T1 |

## 2. Proposed — Chờ Triển khai

| ID | Hạng mục | Ghi chú |
|---|---|---|
| T1 | `src/datasets/loader.py` + `tests/test_loader.py` | Nạp AirPassengers & sinh White Noise (`N=1000`) |
| T2 | `src/models/autocorr.py` + `tests/test_autocorr.py` | ACF/PACF 40 lags & đối chứng White Noise ngưỡng 95% |
| T3 | `src/models/decomposition.py` + `tests/test_decomposition.py` | Phân rã STL & Classical Multiplicative |
| T4 | `src/datasets/quality.py`, `src/models/outliers.py` + `tests/test_quality.py` | Missing (`ffill`/`interpolate`) & Outliers (Rolling, Z-score, IQR) |
| T5 | `src/predict/summary.py`, `src/evaluation/plots.py`, `pipeline.py` + `tests/test_pipeline.py` | Sinh 8 biểu đồ chuẩn & `summary.json` |
| T6 | `notebooks/lab01_eda.ipynb` & `walkthrough.md` Section 2–3 | Diễn giải hình ảnh & hoàn thiện báo cáo 7 mục |

## 3. TBD — Nội dung Cần Kiểm tra Môi trường

- Kiểm tra môi trường Python hiện tại đã cài sẵn `numpy`, `pandas`, `matplotlib`, `seaborn`, `statsmodels` chưa trước khi triển khai `T1`.

## 4. Nhật ký Milestone & Kiểm chứng

### Milestone M0 (Bootstrap & Full Spec Breakdown) — 2026-12-13
- **Phạm vi:** Hoàn thiện đặc tả chi tiết `DEFINE.md`, `DESIGN.md` (chữ ký module L0–L4, luồng dữ liệu, 6 Task Breakdown TDD) và `walkthrough.md` Section 1.
- **Kiểm chứng:** `pytest labs/lab01/tests/ -q` và kiểm tra zero-emoji.
- **Giới hạn:** Chưa viết mã nguồn nghiệp vụ `T1`–`T6` và chưa chạy thực nghiệm trên dữ liệu thật.
