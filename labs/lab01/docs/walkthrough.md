# Walkthrough — Lab 1: Khám phá, ACF/PACF, White Noise, Decomposition & Chất lượng Dữ liệu

---

## Section 1 — Spec & Baseline Setup (Mục 1.0)

### 1.0. Tóm tắt Hiểu đề & Hợp đồng Thực thi
- **Bài toán:** Thực hành 6 bài tập phân tích cấu trúc chuỗi thời gian (ACF/PACF đến 40 lags, kiểm tra White Noise 1000 điểm, phân rã STL/Classical, xử lý missing & outliers, trực quan hóa mùa vụ và báo cáo đánh giá tính khả thi dự báo).
- **Dữ liệu chuẩn:** AirPassengers (144 quan sát theo tháng, 1949–1960), Synthetic White Noise (`N=1000`, `seed=42`), và bản sao giả lập NaN/Outliers.
- **Mốc Baseline & Ngưỡng chấp nhận:**
  - White Noise: Tỷ lệ lag ngoài dải tin cậy 95% ($\pm 1.96/\sqrt{1000}$) xấp xỉ $\le 5\%$.
  - Data Quality: Sau `ffill` và `interpolate`, số lượng missing phải bằng `0`.

---

## Section 2 — Methods & Experiment Changelog

*(Sẽ cập nhật chi tiết phương pháp, tham số, log chạy và nhận xét hình ảnh thực tế tại đây khi triển khai.)*

---

## Section 3 — Results, Diagnostics & Final Technical Report

*(Sẽ tổng hợp kết quả 6 bài tập và báo cáo kết luận khả năng dự báo của chuỗi dữ liệu sau khi chạy thực nghiệm.)*
