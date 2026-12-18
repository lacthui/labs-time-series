# Plan Progress & Breakdown Theo Playbook `docs/` — Lab 2 (`a10.csv`)

> **Nhánh Git:** `lab2` | **Dataset duy nhất:** Monthly Retail Sales (`a10.csv`)  
> **Nguyên tắc:** Mọi giai đoạn đều ánh xạ 1-1 tới tài liệu chuẩn trong `docs/` và 3 Notebooks (`01_eda.ipynb`, `02_feature_engineering.ipynb`, `03_modeling.ipynb`).

---

## 1. Bảng Ánh xạ Phần việc theo `docs/`

| Phần | Giai đoạn | Tài liệu `docs/` tham chiếu | Notebook / Module thực thi | Artifact đầu ra |
| :--- | :--- | :--- | :--- | :--- |
| **Phần 0** | Đặc tả & Kiến trúc | `docs/engineering/README.md`, `docs/adr/README.md` | `DEFINE.md`, `DESIGN.md`, `CONSTRAINTS.md`, `walkthrough.md` | Hợp đồng I/O & Ngưỡng chất lượng |
| **Phần 1** | EDA & ADF chuỗi gốc | `docs/eda.md`, `docs/time_series.md` | `src/datasets/loader.py`, `notebooks/01_eda.ipynb` | Bảng EDA, Split 80/20, `01_a10_overview.png` |
| **Phần 2** | Feature Engineering | `docs/feature.md`, `docs/time_series.md` | `src/models/stationarity.py`, `notebooks/02_feature_engineering.ipynb` | ADF `d=1`, `D=1 (s=12)`, `02_*.png`, `03_*.png`, `04_*.png` |
| **Phần 3** | Modeling & Diagnostics | `docs/time_series.md`, `docs/engineering/README.md` | `src/models/arima_sarima.py`, `notebooks/03_modeling.ipynb`, `report/index.html` | `AIC/BIC`, `MAE/RMSE/MAPE`, `05_*.png`, `06_*.png`, `viva_qa.md` |

---

## 2. Breakdown Chi tiết Từng Phần

### Phần 0: Đặc tả & Chuẩn kỹ thuật (`docs/engineering/README.md`, `docs/adr/README.md`)
- [x] **P0.1:** Chuyển sang nhánh `lab2` (`git checkout lab2`).
- [x] **P0.2:** Chốt phạm vi 1 dataset (`a10.csv`) trong `DEFINE.md` và kiến trúc phân tầng `L0`–`L5` trong `DESIGN.md`.
- [x] **P0.3:** Thiết lập `CONSTRAINTS.md` (no shuffle, no data leakage, zero-emoji) và Section 1 của `walkthrough.md`.

### Phần 1: EDA & Kiểm định Tính dừng (`docs/eda.md`, `docs/time_series.md` -> `01_eda.ipynb`)
- [x] **P1.1:** Tải `a10.csv`, parse cột `date` thành `DatetimeIndex`, kiểm tra missing values (`missing_count = 0`, `n_obs = 204`).
- [x] **P1.2:** Khóa split chronological **80% Train (163) / 20% Test (41)** trước khi phân tích sâu (`src/datasets/loader.py`).
- [x] **P1.3:** Vẽ `01_a10_overview.png` kèm Rolling Mean & Std 12 tháng để nhận diện xu hướng và mùa vụ.
- [x] **P1.4 (Bài 2):** Chạy kiểm định ADF trên `train_raw` (`ADF = 2.2309`, `p = 0.998907`) -> Kết luận không dừng.

### Phần 2: Feature Engineering — Sai phân & ACF/PACF (`docs/feature.md`, `docs/time_series.md` -> `02_feature_engineering.ipynb`)
- [x] **P2.1 (Bài 3):** Thực hiện sai phân bậc 1 (`d=1`) trên `train` và chạy ADF lần 2 (`ADF = -1.7061`, `p = 0.427986` -> chưa dừng hoàn toàn do còn mùa vụ `s=12`).
- [x] **P2.2:** Thực hiện sai phân thường + mùa vụ (`d=1, D=1, s=12`) và chạy ADF lần 3 (`ADF = -8.7879`, `p = 2.28e-14` -> đạt tính dừng).
- [x] **P2.3 (Bài 4):** Vẽ ACF/PACF chuỗi dừng (`03_a10_acf_pacf_diff1.png`, `04_a10_acf_pacf_seasonal.png`) để biện luận chọn `(p, d, q)` và `(P, D, Q, 12)`.

### Phần 3: Modeling, Diagnostics, Report & QA (`docs/time_series.md` -> `03_modeling.ipynb`)
- [x] **P3.1 (Bài 5.2):** Fit `ARIMA(1,1,1)`, `ARIMA(2,1,1)` và `SARIMA(1,1,1)x(1,1,1,12)` trên `Train (80%)`, ghi nhận `AIC`, `BIC`, `converged`.
- [x] **P3.2 (Bài 5.3):** Chẩn đoán phần dư (`mean`, `std`, ACF phần dư, kiểm định `Ljung-Box` lag 10 & 20) qua `05_a10_arima_residuals.png` và `05b_a10_sarima_residuals.png`.
- [x] **P3.3 (Bài 5.4 & 5.5):** Dự báo trên `Test (20%)`, tính `MAE`, `RMSE`, `MAPE (%)` và vẽ `06_a10_forecasts_compare.png`.
- [x] **P3.4:** Publish artifact `lab02_v2` sang `outputs/published/lab02/` và sinh `report/index.html` toàn màn hình.
- [x] **P3.5:** Hoàn thiện `walkthrough.md` Section 2 & 3, `viva_qa.md` (9 câu hỏi xoáy sâu + checklist tick), và chạy pass 100% `pytest`.
