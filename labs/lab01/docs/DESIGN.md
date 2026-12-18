# DESIGN — Kiến trúc Kỹ thuật Lab 1

## 1. Kiến trúc Phân tầng (Clean Architecture L0–L4)

Phụ thuộc một chiều từ tầng cao xuống tầng thấp (`L4 -> L3 -> L2 -> L1 -> L0`):

| Tầng | Thư mục | Vai trò trong Lab 1 |
|---|---|---|
| L0 | `src/utils/` | Đọc `config/default_config.yaml`, cố định `seed=42`, I/O JSON/YAML, provenance |
| L1 | `src/datasets/` | Nạp AirPassengers, sinh Synthetic White Noise (`N=1000`), tạo dữ liệu giả lập missing/outliers, xử lý `ffill` / `interpolate` |
| L2 | `src/models/` | Logic phân tích thống kê: tính ACF/PACF (`nlags=40`), phân rã STL/Classical, phát hiện outlier (Rolling, Z-score/IQR) |
| L3 | `src/predict/` | Tổng hợp kết quả phân tích & trích xuất bảng thống kê chuẩn hóa |
| L4 | `src/evaluation/` | Sinh bộ biểu đồ chuẩn (ACF/PACF, Decomposition, Seasonality Heatmap, Data Quality before/after) và báo cáo đánh giá |

---

## 2. Luồng Dữ liệu Chính

1. **Load & Index:** Nạp chuỗi theo tháng -> chuyển cột thời gian thành `DatetimeIndex` -> `sort_index()`.
2. **ACF/PACF & White Noise:** Tính `acf`/`pacf` đến `nlags=40` cho cả AirPassengers và White Noise (`N=1000`), kiểm tra ngưỡng $\pm 1.96 / \sqrt{N}$.
3. **Decomposition:** Thực hiện `STL` hoặc `seasonal_decompose(period=12)` -> tách 4 thành phần.
4. **Data Quality:** Chèn NaN có kiểm soát -> đo `isna().sum()` -> áp dụng `ffill` và `interpolate` -> phát hiện outlier qua Rolling stats / Z-score / IQR.
5. **Visualization:** Vẽ Line, Rolling (`window=12`), Seasonal monthly plot, Heatmap `month x year`.

---

## 3. Rủi ro Kỹ thuật & Biện pháp

- **Rủi ro chọn sai mô hình phân rã (Additive vs Multiplicative):** AirPassengers có biên độ mùa vụ tăng theo trend; cần kiểm tra hoặc dùng `STL` / `multiplicative` (hoặc log-transform) và ghi rõ trong `walkthrough.md`.
- **Rủi ro nội suy xuyên biên:** Khi xử lý missing bằng `interpolate`, chỉ dùng nội suy tuyến tính/thời gian hợp lệ, không dùng giá trị tương lai khi đánh giá chất lượng.
