# Plan Progress & Breakdown Theo Playbook `docs/` — Lab 2 (`a10.csv`)

> **Nhánh Git:** `lab1` (đã merge `lab2`) | **Dataset duy nhất:** Monthly Retail Sales (`a10.csv`)
> **Run đã publish:** `lab02_v5` | **Cập nhật:** 2026-12-23
> **Nguyên tắc:** Mọi giai đoạn đều ánh xạ 1-1 tới tài liệu chuẩn trong `docs/` và 3 Notebooks (`01_eda.ipynb`, `02_feature_engineering.ipynb`, `03_modeling.ipynb`).

---

## 1. Bảng Ánh xạ Phần việc theo `docs/`

| Phần | Giai đoạn | Tài liệu `docs/` tham chiếu | Notebook / Module thực thi | Artifact đầu ra |
| :--- | :--- | :--- | :--- | :--- |
| **Phần 0** | Đặc tả & Kiến trúc | `docs/engineering/README.md`, `docs/adr/README.md` | `DEFINE.md`, `DESIGN.md`, `CONSTRAINTS.md`, `walkthrough.md` | Hợp đồng I/O, waiver split, N/A list |
| **Phần 1** | EDA, Outlier IQR & ADF/KPSS chuỗi gốc | `docs/eda.md`, `docs/time_series.md` | `src/datasets/loader.py`, `notebooks/01_eda.ipynb` | Bảng EDA, Split 80/20, `01_*.png` đến `01f_*.png`, `outliers_iqr_train` |
| **Phần 2** | Feature Engineering: sai phân, log, STL vs Classical, ACF/PACF | `docs/feature.md`, `docs/time_series.md` | `src/models/stationarity.py`, `src/models/decomposition.py`, `notebooks/02_feature_engineering.ipynb` | ADF/KPSS `d=1`, `D=1 (s=12)`, `log_diff1`, `decomposition_comparison`, `02_*.png` đến `04_*.png` |
| **Phần 3** | Modeling, Diagnostics & Evaluation | `docs/time_series.md`, `docs/engineering/README.md` | `src/models/arima_sarima.py`, `src/evaluation/pipeline.py`, `notebooks/03_modeling.ipynb`, `report/index.html` | `AIC/BIC`, `MAE/RMSE/MAPE`, `05_*.png`, `06_*.png`, `viva_qa.md`, `report/presentation.md` |
| **Phần 4** | Tái lập & QA | `docs/engineering/README.md` | `scripts/reproduce_results.py`, `scripts/publish_artifacts.py`, `tests/` | Run `lab02_v5`, `outputs/published/lab02/`, `15/15` tests |

---

## 2. Breakdown Chi tiết Từng Phần

### Phần 0: Đặc tả & Chuẩn kỹ thuật
- [x] **P0.1:** Chốt phạm vi 1 dataset (`a10.csv`) trong `DEFINE.md`.
- [x] **P0.2:** Ghi waiver split `80/20` (đề Lab 2) so với `70/15/15` (`docs/time_series.md`); khóa mốc `train_end = 2005-01-01`, `test_start = 2005-02-01`.
- [x] **P0.3:** Ghi danh sách bước N/A theo `docs/time_series.md` (day-of-week, volatility clustering, sin/cos, train-only scaling, lag/rolling feature table, 3D window, multi-step H=5, feature selection, missing handling vì `missing_count = 0`).
- [x] **P0.4:** Cập nhật `DESIGN.md` cho `decomposition.py`, `detect_iqr_outliers`, ACF Bartlett, 3 notebook và `reproduce_results.py`.

### Phần 1: EDA & Kiểm định Tính dừng (`01_eda.ipynb`)
- [x] **P1.1:** Tải `a10.csv`, parse cột `date` thành `DatetimeIndex`, kiểm tra missing values (`missing_count = 0`, `n_obs = 204`).
- [x] **P1.2:** Khóa split chronological đọc từ config **80% Train (163) / 20% Test (41)** (`src/datasets/loader.py` + `pipeline.py`).
- [x] **P1.3:** Vẽ `01_a10_overview.png` kèm Rolling Mean & Std 12 tháng; bộ plot EDA `01b` đến `01e`.
- [x] **P1.4 (Bài 2):** Chạy kiểm định ADF + KPSS trên `train_raw` (`ADF = 2.2309`, `p = 0.998907`; `KPSS stat = 1.8801`, `p = 0.01`) -> Không dừng.
- [x] **P1.5:** Kiểm tra IQR outlier trên Train (`Q1 = 5.2596`, `Q3 = 11.1471`, biên trên `19.9783`): phát hiện `1` điểm `2005-01-01` (`20.7787`) -> ghi nhận xử lý `kept_raw`, không xóa/cắt.

### Phần 2: Feature Engineering — Sai phân, Phân rã & ACF/PACF (`02_feature_engineering.ipynb`)
- [x] **P2.1 (Bài 3):** Sai phân bậc 1 (`d=1`) trên `train`: `ADF = -1.7061`, `p = 0.427986` (ADF chưa dừng do còn mùa vụ `s=12`); `KPSS stat = 0.2847`, `p = 0.10`.
- [x] **P2.2:** Log transform + sai phân bậc 1 (`log_diff1`): `ADF = -3.6595`, `p = 0.00472`; `KPSS stat = 0.1102`, `p = 0.10` -> dừng theo cả hai kiểm định.
- [x] **P2.3:** Sai phân thường + mùa vụ (`d=1, D=1, s=12`): `ADF = -8.7879`, `p = 2.28e-14`; `KPSS stat = 0.0384`, `p = 0.10` -> đạt tính dừng mạnh.
- [x] **P2.4:** So sánh STL vs Classical trên Train (`decomposition_comparison`): `STL resid_std = 0.4020`, `resid_acf12 = 0.1686`; `Classical Multiplicative resid_std = 0.4152`, `resid_acf12 = 0.3677`; `Classical Additive resid_std = 0.5464`, `resid_acf12 = 0.5759` -> chọn STL robust; plot `01f_a10_stl_vs_classical.png`.
- [x] **P2.5 (Bài 4):** ACF/PACF kèm dải phẳng White Noise và dải Bartlett (`03_a10_acf_pacf_diff1.png`, `04_a10_acf_pacf_seasonal.png`); biện luận `(p, d, q)` và `(P, D, Q, 12)`.
  - `d=1`: flat `[1, 11, 12, 13, 23, 24, 25, 35, 36]`; Bartlett `[1, 10, 11, 13, 23, 25, 35]`; PACF `[1, 2, 10, 11, 12, 13, 15]`.

### Phần 3: Modeling, Diagnostics, Report & QA (`03_modeling.ipynb`)
- [x] **P3.1 (Bài 5.2):** Fit `ARIMA(1,1,1)`, `ARIMA(2,1,1)` và `SARIMA(1,1,1)x(1,1,1,12)` trên `Train (80%)`, ghi nhận `AIC`, `BIC`, `converged`.
- [x] **P3.2 (Bài 5.3):** Chẩn đoán phần dư (`mean`, `std`, ACF phần dư, `Ljung-Box` lag 10 & 20) qua `05_a10_arima_residuals.png` và `05b_a10_sarima_residuals.png`.
- [x] **P3.3 (Bài 5.4 & 5.5):** Dự báo trên `Test (20%)`, tính `MAE`, `RMSE`, `MAPE (%)` và vẽ `06_a10_forecasts_compare.png`; ghi chú AIC ARIMA vs SARIMA không so trực tiếp.
- [x] **P3.4:** Chạy pipeline bằng `scripts/reproduce_results.py --run-id lab02_v5`, publish `lab02_v5` sang `outputs/published/lab02/` (19 file) và sinh `report/index.html`.
- [x] **P3.5:** Chạy lại 3 notebook trên artifact v5; hoàn thiện `walkthrough.md`, `viva_qa.md` và `report/presentation.md`.
- [x] **P3.6:** Bổ sung test KPSS, log transform, IQR outlier, STL vs Classical, ACF Bartlett và pipeline end-to-end; `pytest labs/lab02/tests -q` pass `15/15`.
