# Walkthrough — Lab 2: Kiểm định ADF & Mô hình ARIMA / SARIMA

## Section 1: Spec & Baseline Setup

### 1.0. Tóm tắt Cách hiểu Đề & Hợp đồng Dữ liệu
- **Dataset duy nhất:** Monthly Retail Sales (`a10.csv` — doanh số bán lẻ hàng tháng theo chuỗi thời gian đơn biến).
- **Mục tiêu:** Đánh giá tính dừng bằng kiểm định **ADF**, xác định bậc sai phân `d`, dùng **ACF/PACF** trên chuỗi dừng để chọn cặp `(p, q)`, huấn luyện các mô hình `ARIMA(p, d, q)` (và đối chứng `SARIMA` với `s=12` trên chính `a10.csv`), chẩn đoán phần dư và đánh giá dự báo trên tập Test 20%.
- **Hợp đồng Anti-Leakage:** Chia tập theo đúng thứ tự thời gian `Train (80%)` / `Test (20%)`, tuyệt đối không shuffle; mọi bước chọn tham số `(p, q)` và fit mô hình chỉ thực hiện trên tập `Train`.

### 1.1. Mô hình Baseline & Ngưỡng Chấp nhận
- **Baseline 1:** `ARIMA(1, 1, 1)` trên `Train (80%)`.
- **Ứng viên đối chứng:** `ARIMA(2, 1, 1)` và `SARIMA(1, 1, 1)x(1, 1, 1, 12)` (khai thác thêm chu kỳ mùa vụ 12 tháng của doanh số bán lẻ).
- **Ngưỡng nghiệm thu:**
  - Chuỗi sau sai phân đạt tính dừng (`ADF p-value < 0.05`).
  - Mô hình hội tụ (`converged = True`), ghi đầy đủ `AIC`, `BIC`, `MAE`, `RMSE`, `MAPE (%)` từ run thực tế.
  - Mọi unit test trong `labs/lab02/tests/` pass 100%, văn bản sạch không emoji.

---

## Section 2: Methods & Experiment Changelog
- **Dữ liệu (`src/datasets/loader.py`):** `a10.csv` gồm `204` quan sát theo tháng (`1991-07-01` đến `2008-06-01`), `missing = 0`, `mean = 10.6944`, `std = 5.957`. Chia chronological `Train = 163` (`1991-07-01` đến `2005-01-01`) / `Test = 41` (`2005-02-01` đến `2008-06-01`).
- **Kiểm định ADF & Sai phân (`src/models/stationarity.py`):**
  - Chuỗi gốc `train_raw`: `ADF = 2.2309`, `p-value = 0.998907` -> **Không dừng**.
  - Sau sai phân bậc 1 (`d=1`): `ADF = -1.7061`, `p-value = 0.427986` -> **Chưa dừng ở mức 5%** do vẫn còn chu kỳ mùa vụ 12 tháng rất mạnh (`sig_acf_lags = [1, 11, 12, 13, 23, 24, 25, 35, 36]`).
  - Sau sai phân thường + mùa vụ (`d=1, D=1, s=12`): `ADF = -8.7879`, `p-value = 2.28e-14` -> **Đạt tính dừng**.

---

## Section 3: Results, Diagnostics & Final Technical Report

### 3.1. Bảng So sánh Kết quả Thực nghiệm (`outputs/published/lab02/metrics/summary.json`)

| Mô hình | AIC | BIC | Converged | MAE | RMSE | MAPE (%) | Ljung-Box p (Lag 10 / 20) | Max Error (Ngày) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ARIMA(1, 1, 1)` | 582.47 | 591.73 | True | 3.6667 | 4.6243 | 18.0387% | 0.3857 / 0.0000 | 12.1266 (`2008-01-01`) |
| `ARIMA(2, 1, 1)` | 584.46 | 596.81 | True | 3.6702 | 4.6285 | 18.0551% | 0.3833 / 0.0000 | 12.1328 (`2008-01-01`) |
| `SARIMA(1, 1, 1)x(1, 1, 1, 12)` | **231.11** | **245.67** | True | **1.5024** | **1.9453** | **8.6948%** | 0.0712 / **0.4924** | **4.0543** (`2006-02-01`) |

### 3.2. Chẩn đoán & Kết luận
- Giữa 2 ứng viên ARIMA thuần, `ARIMA(1,1,1)` tối ưu hơn `ARIMA(2,1,1)` vì `AIC/BIC` thấp hơn và sai số ngang nhau. Tuy nhiên, phần dư của cả hai vẫn còn tự tương quan ở lag mùa vụ (`lb_lag_20_pval = 0.0`), dẫn đến hụt đỉnh tháng 1 (`max_abs_error = 12.13`).
- Khi bổ sung thành phần mùa vụ `s=12` bằng `SARIMA(1,1,1)x(1,1,1,12)`, `AIC` giảm từ `582.47` xuống `231.11`, `RMSE` giảm hơn một nửa (từ `4.6243` xuống `1.9453`), `MAPE` giảm từ `18.04%` xuống `8.69%`, và phần dư đạt White Noise (`lb_lag_20_pval = 0.4924 > 0.05`).
