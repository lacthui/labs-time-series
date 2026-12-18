# DESIGN — Kiến trúc Kỹ thuật Lab 3

## 1. Kiến trúc Phân tầng (Clean Architecture L0–L4)

| Tầng | Thư mục | Vai trò trong Lab 3 |
|---|---|---|
| L0 | `src/utils/` | Config loader, seed=42, logging, provenance |
| L1 | `src/datasets/` | Đọc `AEP_hourly.csv`, sort `DatetimeIndex`, tạo lag features (`shift(1..p)`), rolling mean/std nhân quả, tách `(X, y)` và chronological split |
| L2 | `src/models/` & `src/training/` | Huấn luyện Linear Regression, Random Forest, XGBoost; chạy `TimeSeriesSplit` tuning |
| L3 | `src/predict/` | Dự báo 1-step và multi-step recursive forecasting |
| L4 | `src/evaluation/` | Tính MAE/RMSE/MAPE, trích xuất Feature Importance và vẽ đồ thị đối chiếu |

---

## 2. Hợp đồng Dữ liệu & Chống Rò rỉ

- **Tạo đặc trưng nhân quả:**
  - `lag_k = y.shift(k)` với $k \in \{1, \dots, p\}$.
  - `roll_mean_w = y.shift(1).rolling(w).mean()` (bắt buộc `shift(1)` trước `rolling` để loại bỏ giá trị `y_t`).
- **Xử lý NaN đầu chuỗi:** Loại bỏ `max(p, max(rolling_windows))` dòng đầu sau khi tạo features trước khi tách Train/Test.
- **Chia tập:** `X_train, y_train` và `X_test, y_test` chia theo chỉ số thời gian, không shuffle.

---

## 3. Rủi ro Kỹ thuật

- **Tăng số lag $p$ quá lớn:** Làm tăng chiều dữ liệu, giảm số mẫu huấn luyện và có thể gây overfitting hoặc đa cộng tuyến; cần theo dõi qua `TimeSeriesSplit`.
- **Tích lũy sai số ở Multi-step Recursive:** Sai số bước `t+1` được đưa lại làm lag cho bước `t+2`, dẫn đến trôi dạt dự báo khi horizon dài.
