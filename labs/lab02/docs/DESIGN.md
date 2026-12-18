# DESIGN — Kiến trúc Kỹ thuật Lab 2

## 1. Kiến trúc Phân tầng (Clean Architecture L0–L4)

| Tầng | Thư mục | Vai trò trong Lab 2 |
|---|---|---|
| L0 | `src/utils/` | Config loader, seed, JSON/YAML I/O, provenance |
| L1 | `src/datasets/` | Tải/đọc `a10.csv` và `airline-passengers.csv`, parse `DatetimeIndex`, chia chronological `80/20` |
| L2 | `src/models/` | Kiểm định ADF (`adfuller`), phép sai phân `(d, D)`, wrapper cho `ARIMA` và `SARIMAX` |
| L3 | `src/predict/` | Sinh dự báo out-of-sample trên độ dài tập test và trả về khoảng tin cậy (nếu có) |
| L4 | `src/evaluation/` | Tính MAE, RMSE, MAPE, AIC/BIC, chẩn đoán phần dư (mean, ACF) và vẽ biểu đồ đối chiếu |

---

## 2. Luồng Dữ liệu & Kiểm soát Rò rỉ

1. Nạp CSV -> chuyển cột ngày sang `DatetimeIndex` -> sắp xếp tăng dần.
2. Tách `train = series[:split_idx]` (80%) và `test = series[split_idx:]` (20%) trước khi fit mô hình.
3. Kiểm định ADF và phân tích ACF/PACF thực hiện trên phần dữ liệu huấn luyện (hoặc chuỗi đã sai phân tương ứng) để chọn `(p, d, q)` và `(P, D, Q, 12)`.
4. Fit `ARIMA`/`SARIMAX` chỉ trên `train`, dự báo `len(test)` bước và đánh giá trên `test`.

---

## 3. Rủi ro Kỹ thuật

- **Không hội tụ khi fit ARIMA/SARIMA:** Có thể xảy ra với bậc `(p, q)` lớn; cần ghi nhận cảnh báo hội tụ (`mle_retvals['converged']`) và ưu tiên mô hình đơn giản có AIC/BIC tốt.
- **Nhạy cảm với outliers của RMSE và chia 0 của MAPE:** Kiểm tra mẫu bằng 0 trước khi tính MAPE, báo cáo đồng thời cả MAE, RMSE, MAPE.
