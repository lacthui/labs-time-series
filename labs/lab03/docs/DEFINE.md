# 1. PROJECT NAME

- **Official Project Name / Short Name:** lab03
- **Tên mô tả:** Lab 3 — Dự báo Chuỗi Thời Gian Đơn Biến bằng Machine Learning (XGBoost, Random Forest & TimeSeriesSplit)
- **Domain:** Machine Learning Time-Series Forecasting
- **Project Type:** Supervised Regression on Univariate Time-Series
- **Mô tả ngắn:** Biến đổi chuỗi tiêu thụ điện năng hàng giờ `AEP_hourly.csv` thành bài toán học có giám sát bằng lag features và rolling statistics, huấn luyện XGBoost Regressor, tối ưu bằng `TimeSeriesSplit`, dự báo multi-step và đối chiếu với Random Forest & Linear Regression.

---

# 2. PROBLEM

## 2.1. Current Situation (Hiện trạng)
Dữ liệu tiêu thụ năng lượng hàng giờ (`AEP_hourly`) có độ dài lớn (hơn 10 năm) với đa chu kỳ (giờ trong ngày, ngày trong tuần, mùa trong năm) và quan hệ phi tuyến. Các mô hình tuyến tính cổ điển như ARIMA gặp khó khăn với chuỗi dài tần suất cao và nhiều mùa vụ lồng nhau.

## 2.2. Pain Points (Điểm đau)
| Nhóm | Vấn đề |
|---|---|
| Mô hình ML | Cần chuyển đổi chuỗi thời gian sang bảng `(X, y)` nhưng rất dễ rò rỉ dữ liệu nếu tính rolling hoặc split sai |
| Tuning | Không thể dùng `KFold` ngẫu nhiên; bắt buộc dùng `TimeSeriesSplit` |

---

# 3. TARGET USER

| Attribute | Description | Requirement |
|---|---|---|
| User Group | Sinh viên / Kỹ sư ML thực hành Lab 3 | Pipeline chuyển đổi Supervised Learning sạch, tái lập |
| Goals | Đạt dự báo chính xác trên `AEP_hourly.csv` và hiểu rõ vai trò từng lag | Đầy đủ MAE/RMSE/MAPE, Feature Importance, Multi-step & CV |
| Interface | Python modules (`src/`) + Notebook + `walkthrough.md` | 0 emoji, đọc config chuẩn |

---

# 4. INPUT / OUTPUT

## 4.1. Input Specification
- **Dataset:** `AEP_hourly.csv` (cột `Datetime` và `AEP_MW`).
- **Cấu hình mặc định (`config/default_config.yaml`):**

| Tham số | Kiểu / Đơn vị | Giá trị Confirmed |
|---|---|---|
| `target_col` | `str` | `AEP_MW` |
| `num_lags` | `int` (hours) | `24` |
| `rolling_windows` | `list[int]` (hours) | `[6, 24]` |
| `train_ratio` | `float` | `0.80` |
| `test_ratio` | `float` | `0.20` |
| `n_splits_cv` | `int` | `5` |
| `horizon` | `int` (steps) | `24` |

## 4.2. Output Specification
- Ma trận đặc trưng `(X, y)` sạch không NaN sau `dropna()`.
- Bảng so sánh MAE, RMSE, MAPE của Linear Regression (Baseline), Random Forest và XGBoost.
- Biểu đồ Feature Importance, kết quả `TimeSeriesSplit` và dự báo multi-step.

---

# 5. CORE FEATURES & MODELS (Scope Boundary)

1. **Lag & Rolling Feature Builder:** Tạo `lag_1..lag_p` và `rolling_mean`, `rolling_std` nhân quả (`shift(1)` trước rolling).
2. **Baseline & ML Models:** Linear Regression (Baseline), Random Forest Regressor, XGBoost Regressor.
3. **TimeSeriesSplit Tuner:** Tìm siêu tham số hợp lệ theo trục thời gian.
4. **Multi-step Recursive Forecaster:** Dự báo nhiều bước tiếp theo và đo độ suy giảm sai số theo horizon.

*(Ngoài phạm vi: Deep Learning LSTM và chuỗi đa biến — thuộc Lab 4.)*

---

# 6. EVALUATION CRITERIA

- **Chỉ số đo lường:** MAE, RMSE, MAPE trên tập test theo thời gian.
- **Anti-leakage Gate:** Kiểm tra mọi đặc trưng tại thời điểm `t` chỉ sử dụng thông tin `<= t-1`; `TimeSeriesSplit` đảm bảo `max(train_idx) < min(val_idx)`.
- **Kiểm thử tự động:** `pytest tests/ -q` pass 100%.
