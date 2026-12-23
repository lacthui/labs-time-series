# DESIGN — Kiến trúc Phân tầng Lab 2 (`labs/lab02/`)

## 1. Kiến trúc Phân tầng (L0 -> L5) và Phụ thuộc Một chiều
- `L0 Utils` (`src/utils/`): Quản lý seed (`seed.py`), cấu hình (`config.py`), IO (`io.py`), logging (`logging_utils.py`), provenance (`provenance.py`). `DataConfig` cho phép `val_ratio = 0` để cấu hình split `80/0/20` hợp lệ.
- `L1 Datasets` (`src/datasets/loader.py`): Tải `a10.csv` (cache cục bộ trong `outputs/cache/` hoặc fallback URL), chuyển `date` thành `DatetimeIndex`, kiểm tra missing/tần suất, chia chronological theo `data.train_ratio` từ config (`80% Train / 20% Test`), và `detect_iqr_outliers` (chỉ phát hiện, không tự sửa chuỗi).
- `L2 Models` (`src/models/`):
  - `stationarity.py`: `run_adf_test`, `run_kpss_test`, `apply_log_transform`, `apply_differencing`, `compute_acf_pacf_values` (dải phẳng White Noise + dải Bartlett cho ACF).
  - `decomposition.py`: `compare_stl_vs_classical` (STL robust vs Classical multiplicative/additive trên Train).
  - `arima_sarima.py`: `fit_evaluate_arima`, `fit_evaluate_sarima`, `diagnose_residuals`.
- `L3 Evaluation` (`src/evaluation/`):
  - `plots.py`: Sinh bộ biểu đồ tiếng Việt chất lượng cao (`DPI=150`), gồm 15 biểu đồ (`01` đến `01f`, `02` đến `02c`, `03`, `04`, `05`, `05b`, `06`, `06b`); biểu đồ `01f` so sánh STL vs Classical; ACF hiển thị dải phẳng và dải Bartlett.
  - `pipeline.py`: Chạy end-to-end Lab 2 theo config, lưu `metrics/summary.json`, `plots/*.png`, `config.yaml`, `environment_snapshot.json`, `provenance.json`. Có kiểm tra IQR outlier trên Train và ghi rõ cách xử lý vào summary.
- `L4 Presentation & Artifacts`: `notebooks/01_eda.ipynb`, `notebooks/02_feature_engineering.ipynb`, `notebooks/03_modeling.ipynb`, `scripts/reproduce_results.py`, `scripts/publish_artifacts.py`, `scripts/generate_html_report.py`, `report/index.html`, `report/presentation.md`.
- `L5 Quality Gate` (`tests/`): `test_config.py`, `test_utils.py`, `test_lab02_pipeline.py` (loader, split anti-leakage, ADF/KPSS, log, IQR, decomposition, ACF Bartlett, ARIMA/SARIMA và pipeline end-to-end).

## 2. Quy tắc Chống Rò rỉ Dữ liệu
- Mọi bước phân tích ACF/PACF chọn `(p, q)`, phân rã STL/Classical, kiểm tra IQR và `fit` tham số mô hình `ARIMA`/`SARIMA` chỉ thực hiện trên tập `Train (80%)`.
- Không sửa hoặc nội suy điểm outlier ở cuối Train; quyết định `kept_raw` được ghi bằng lý do trong summary để tránh làm lệch mức cuối chuỗi trước khi dự báo.
- Tập `Test (20%)` chỉ dùng để tính MAE/RMSE/MAPE sau khi mô hình đã fit và chẩn đoán xong.
