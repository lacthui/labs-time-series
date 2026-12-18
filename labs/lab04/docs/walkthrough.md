# Walkthrough — Lab 4: Dự báo Chuỗi Thời Gian Đa Biến (Electricity Load + Weather)

---

## Section 1 — Spec & Baseline Setup (Mục 1.0)

### 1.0. Tóm tắt Hiểu đề & Hợp đồng Thực thi
- **Bài toán:** Dự báo `load_{t+1}` từ lịch sử 24 giờ gần nhất ($L = 24$) của 4 biến `[load, temperature, humidity, wind_speed]`, so sánh 3 nhóm mô hình: **VAR** (Statistical Baseline), **XGBoost** (ML với lag + rolling 6h/24h/trend) và **LSTM** (`LSTM(64) -> LSTM(32) -> Dense(1)`), đánh giá bằng **Walk-forward Validation** (RMSE, MAE, MAPE). Kèm phần mở rộng nâng cao Traffic Forecasting (`METR-LA` / `PEMS-BAY`).
- **Chiến lược chia tập & Tiền xử lý:** Chronological split **70% Train / 15% Validation / 15% Test**; `StandardScaler` fit duy nhất trên Train.
- **Mốc Baseline & Ngưỡng chấp nhận:**
  - Baseline thống kê: **VAR** (sau kiểm định ADF & chọn lag theo AIC/BIC).
  - Mô hình đối chứng: **XGBoost** và **LSTM** (LSTM phải pass 1-Batch Sanity Overfit trước khi train toàn tập).

---

## Section 2 — Methods & Experiment Changelog

*(Sẽ cập nhật chi tiết EDA đa biến, cấu hình thí nghiệm VAR/XGBoost/LSTM, kết quả 1-Batch Sanity Overfit và log Walk-forward Backtesting tại đây.)*

---

## Section 3 — Results, Diagnostics & Final Technical Report

*(Sẽ tổng hợp bảng so sánh RMSE, MAE, MAPE giữa VAR, XGBoost, LSTM, phân tích overfitting và trả lời 6 câu hỏi phân tích sau khi chạy thực nghiệm.)*
