# DESIGN — Kiến trúc Phân tầng Lab 2 (`labs/lab02/`)

## 1. Kiến trúc Phân tầng (L0 -> L5) và Phụ thuộc Một chiều
- `L0 Utils` (`src/utils/`): Quản lý seed (`seed.py`), cấu hình (`config.py`), IO (`io.py`), logging (`logging_utils.py`), provenance (`provenance.py`).
- `L1 Datasets` (`src/datasets/loader.py`): Tải `a10.csv` (có cache cục bộ trong `outputs/runs/` hoặc fallback URL), chuyển `date` thành `DatetimeIndex`, kiểm tra missing/tần suất, chia chronological `80% Train / 20% Test`.
- `L2 Models` (`src/models/`):
  - `stationarity.py`: `run_adf_test`, `apply_differencing`, `compute_acf_pacf_values`.
  - `arima_sarima.py`: `fit_evaluate_arima`, `fit_evaluate_sarima`, `diagnose_residuals`.
- `L3 Evaluation` (`src/evaluation/`):
  - `plots.py`: Sinh bộ biểu đồ tiếng Việt chất lượng cao (`DPI=150`, lưới thoáng, nhãn rõ).
  - `pipeline.py`: Chạy end-to-end Lab 2, lưu `metrics/summary.json`, `plots/*.png`, `config.yaml`, `environment_snapshot.json`, `provenance.json`.
- `L4 Presentation & Artifacts`: `notebooks/lab02_arima_sarima.ipynb`, `scripts/publish_artifacts.py`, `scripts/generate_html_report.py`, `report/index.html`.
- `L5 Quality Gate` (`tests/`): Kiểm thử đơn vị cho loader, split anti-leakage, ADF, differencing, ARIMA/SARIMA và pipeline.

## 2. Quy tắc Chống Rò rỉ Dữ liệu
- Mọi bước phân tích ACF/PACF chọn `(p, q)` và `fit` tham số mô hình `ARIMA`/`SARIMA` chỉ thực hiện trên tập `Train (80%)` (hoặc chuỗi dừng của `Train` đối với mô hình hóa), tuyệt đối không dùng thông tin từ `Test (20%)` để chọn tham số hay fit scaler/model.
