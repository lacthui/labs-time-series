# 1. PROJECT NAME

- **Official Project Name / Short Name:** lab02
- **Tên mô tả:** Lab 2 — Kiểm định ADF & Dự báo Chuỗi Thời Gian với ARIMA / SARIMA
- **Domain:** Statistical Time-Series Forecasting
- **Project Type:** Univariate Time-Series Forecasting (ARIMA / SARIMA)
- **Mô tả ngắn:** Thực hiện kiểm định tính dừng ADF, sai phân thường và mùa vụ, xác định bậc `(p, d, q)` và `(P, D, Q, s)` qua ACF/PACF, huấn luyện ARIMA trên `a10.csv` và SARIMA trên `airline-passengers.csv`.

---

# 2. PROBLEM

## 2.1. Current Situation (Hiện trạng)
Các chuỗi doanh số bán lẻ và lượng hành khách hàng không thường không dừng (có trend và mùa vụ mạnh). Nếu fit mô hình hồi quy tự tương quan trực tiếp trên chuỗi không dừng sẽ dẫn đến kết quả giả mạo hoặc dự báo trôi dạt.

## 2.2. Pain Points (Điểm đau)
| Nhóm | Vấn đề |
|---|---|
| Mô hình thống kê | ARIMA thuần không nắm bắt được chu kỳ mùa vụ `s=12` |
| Dữ liệu | Cần kiểm chứng tính dừng trước và sau sai phân, đồng thời tránh rò rỉ dữ liệu khi chia tập |

---

# 3. TARGET USER

| Attribute | Description | Requirement |
|---|---|---|
| User Group | Sinh viên / Kỹ sư Data Science thực hành Lab 2 | Quy trình kiểm định ADF -> sai phân -> ARIMA/SARIMA chuẩn xác |
| Goals | Nắm vững cách chọn tham số `(p, d, q)(P, D, Q, s)` và chẩn đoán phần dư | Đầy đủ AIC/BIC, MAE/RMSE/MAPE và biểu đồ |
| Interface | Python modules (`src/`) + Notebook + `walkthrough.md` | 0 emoji, tái lập được |

---

# 4. INPUT / OUTPUT

## 4.1. Input Specification
- **Dataset 1:** Monthly Retail Sales (`a10.csv`), cột thời gian chuyển thành `DatetimeIndex`.
- **Dataset 2:** AirPassengers (`airline-passengers.csv`), tần suất tháng, chu kỳ mùa vụ `s = 12`.
- **Cấu hình mặc định (`config/default_config.yaml`):**

| Tham số | Kiểu / Đơn vị | Giá trị Confirmed |
|---|---|---|
| `train_ratio` | `float` | `0.80` |
| `test_ratio` | `float` | `0.20` |
| `split_strategy` | `str` | `chronological` |
| `seasonal_period` | `int` (months) | `12` |
| `adf_alpha` | `float` | `0.05` |

## 4.2. Output Specification
- Bảng kết quả kiểm định ADF (trước & sau sai phân), AIC/BIC của các mô hình ứng viên, MAE/RMSE/MAPE trên tập test 20%.
- Biểu đồ Train / Test / Forecast và đồ thị chẩn đoán phần dư (Residuals & ACF of Residuals).

---

# 5. CORE FEATURES & MODELS (Scope Boundary)

1. **Stationarity Tester:** Kiểm định `adfuller` trên chuỗi gốc và chuỗi sai phân bậc 1 (`d=1`) / sai phân mùa vụ (`D=1, s=12`).
2. **ARIMA Forecaster:** Huấn luyện và so sánh các cấu hình `ARIMA(p, d, q)` trên `a10.csv`.
3. **SARIMA Forecaster:** Huấn luyện `SARIMAX(p, 1, q)(P, 1, Q, 12)` trên `airline-passengers.csv` và so sánh với ARIMA không mùa vụ.
4. **Residual Diagnostics & Evaluator:** Kiểm tra mean phần dư, ACF phần dư và tính MAE, RMSE, MAPE.

*(Ngoài phạm vi: Mô hình Machine Learning cây quyết định và Deep Learning.)*

---

# 6. EVALUATION CRITERIA

- **Chỉ số đo lường:** AIC, BIC (trên train); MAE, RMSE, MAPE (trên test 20%).
- **Điều kiện dừng:** `p-value < 0.05` sau sai phân.
- **Kiểm thử tự động:** `pytest tests/ -q` pass 100%, kiểm tra chronological split không shuffle.
