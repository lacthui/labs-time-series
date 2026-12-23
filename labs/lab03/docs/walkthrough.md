# Walkthrough — Lab 3: Dự báo Chuỗi Thời Gian Đơn Biến bằng Machine Learning

---

## Section 1 — Spec & Baseline Setup (Mục 1.0)

### 1.0. Tóm tắt Hiểu đề & Hợp đồng Thực thi
- **Bài toán:** Chuyển chuỗi tiêu thụ năng lượng hàng giờ `AEP_hourly.csv` (`AEP_MW`) thành bài toán hồi quy có giám sát bằng lag features và rolling mean/std; huấn luyện XGBoost Regressor, tối ưu bằng `TimeSeriesSplit`, dự báo multi-step và so sánh với Random Forest & Linear Regression.
- **Chiến lược chia tập:** Chronological split 80% Train / 20% Test, `TimeSeriesSplit(n_splits=5)` cho tuning.
- **Mốc Baseline & Ngưỡng chấp nhận:**
  - Baseline tối thiểu: Linear Regression trên cùng bộ lag features.
  - Mô hình chính: Random Forest và XGBoost Regressor (kỳ vọng vượt Baseline về MAE, RMSE, MAPE).

---

## Section 2 — Methods & Experiment Changelog

*(Sẽ cập nhật chi tiết pipeline tạo lag/rolling features, kết quả `TimeSeriesSplit` và Feature Importance sau khi chạy thực nghiệm.)*

---

## Section 3 — Results, Diagnostics & Final Technical Report

*(Sẽ tổng hợp bảng so sánh Linear Regression vs Random Forest vs XGBoost, đánh giá multi-step và trả lời 3 câu hỏi phân tích sau khi chạy thực nghiệm.)*
