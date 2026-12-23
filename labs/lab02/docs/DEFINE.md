# DEFINE — Lab 2: Kiểm định ADF & Mô hình ARIMA / SARIMA

## 1. Bài toán & Mục tiêu
Thực hành quy trình chuẩn phân tích tính dừng, kiểm định Augmented Dickey-Fuller (ADF), xác định tham số sai phân `d` và cặp tham số `(p, d, q)` từ ACF/PACF để xây dựng, chẩn đoán phần dư và đánh giá mô hình dự báo chuỗi thời gian `ARIMA` (và đối chứng `SARIMA` với mùa vụ `s=12`) trên **1 dataset duy nhất: Monthly Retail Sales (`a10.csv`)**.

## 2. Hợp đồng Dữ liệu Đầu vào / Đầu ra (Input / Output Contract)
- **Dataset:** Monthly Retail Sales (`a10.csv`, nguồn `selva86/datasets`, doanh số bán lẻ dược phẩm theo tháng tại Úc).
- **Input:** Chuỗi đơn biến theo tháng (`date` -> `DatetimeIndex`, `value` -> `float64`).
- **Chia tập (Anti-Leakage):** Chronological split `80% Train` / `20% Test`, tuyệt đối không shuffle.
- **Output bắt buộc:**
  1. Bảng thống kê EDA & Kiểm định ADF (chuỗi gốc và chuỗi sau sai phân bậc 1 `d=1`).
  2. Biểu đồ ACF/PACF chuỗi dừng kèm lập luận chọn `(p, d, q)`.
  3. Bảng so sánh 2 ứng viên `ARIMA` theo `AIC`, `BIC`, trạng thái hội tụ (`converged`), chẩn đoán phần dư (`mean`, `Ljung-Box p-value`, ACF residuals), và dự báo trên tập Test 20% (`MAE`, `RMSE`, `MAPE (%)`).
  4. Đối chứng thêm `SARIMA(p, d, q)x(P, D, Q, 12)` trên chính `a10.csv` để đánh giá khả năng bắt mùa vụ tháng.
  5. Bộ câu trả lời chi tiết cho toàn bộ câu hỏi Bài 1–5 và bộ vấn đáp phản biện `viva_qa.md`.

## 3. Tiêu chí Nghiệm thu (Acceptance Criteria)
- `pytest tests/test_skeleton_integrity.py -q` và `pytest labs/lab02/tests -q` pass 100%.
- Mọi chỉ số (`ADF`, `p-value`, `AIC`, `BIC`, `MAE`, `RMSE`, `MAPE`) trích xuất từ run thật trong `outputs/runs/<run_id>/`.
- Notebook `notebooks/lab02_arima_sarima.ipynb` và HTML Report `report/index.html` hiển thị đầy đủ bảng số liệu, biểu đồ tiếng Việt rõ nét và trả lời toàn bộ câu hỏi.
