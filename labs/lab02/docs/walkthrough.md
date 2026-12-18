# Walkthrough — Lab 2: Kiểm định ADF & Mô hình ARIMA / SARIMA

---

## Section 1 — Spec & Baseline Setup (Mục 1.0)

### 1.0. Tóm tắt Hiểu đề & Hợp đồng Thực thi
- **Bài toán:** Kiểm định tính dừng (ADF), xác định bậc sai phân `(d, D)` và bậc `(p, q, P, Q)` qua ACF/PACF; huấn luyện và chẩn đoán phần dư cho ARIMA (Dataset 1: `a10.csv` - Monthly Retail Sales) và SARIMA (Dataset 2: `airline-passengers.csv` - AirPassengers, `s=12`).
- **Chiến lược chia tập:** Chronological split **80% Train / 20% Test**, không shuffle.
- **Mốc Baseline & Ngưỡng chấp nhận:**
  - ADF sau sai phân đạt `p-value < 0.05` (bác bỏ $H_0$ có nghiệm đơn vị).
  - Baseline đối chứng: `ARIMA(1,1,1)` trên `a10.csv` và ARIMA không mùa vụ đối chứng với `SARIMA(p,1,q)(P,1,Q,12)` trên `airline-passengers.csv`.
  - Chỉ số đánh giá bắt buộc: AIC, BIC, MAE, RMSE, MAPE.

---

## Section 2 — Methods & Experiment Changelog

*(Sẽ cập nhật chi tiết kết quả ADF, chọn bậc `(p,d,q)` và chẩn đoán phần dư sau khi chạy thực nghiệm.)*

---

## Section 3 — Results, Diagnostics & Final Technical Report

*(Sẽ tổng hợp bảng so sánh ARIMA vs SARIMA và trả lời đầy đủ 9 câu hỏi phân tích sau khi chạy thực nghiệm.)*
