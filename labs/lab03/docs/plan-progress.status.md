# Plan & Progress Tracking — lab03

## 1. Confirmed (Đã Chốt)

| ID | Quyết định | Tiến độ |
|---|---|---|
| C01 | Khởi tạo Lab 3 theo chuẩn Monorepo `time-series` cho `AEP_hourly.csv` (XGBoost, RF, Linear Regression, `TimeSeriesSplit`) | Hoàn tất Spec M0 |

## 2. TBD — Nội dung Cần Làm rõ

- Xác nhận vị trí lưu file `AEP_hourly.csv` trong `labs/lab03/data/raw/AEP_hourly.csv` (tải từ Kaggle).

## 3. Nhật ký Milestone & Kiểm chứng

### Milestone M0 (Bootstrap & Spec Setup) — 2026-12-10
- **Phạm vi:** Khởi tạo cấu trúc `labs/lab03/` và hoàn tất bộ tài liệu đặc tả Section 1.
- **Kiểm chứng:** `pytest labs/lab03/tests/ -q` (chạy kiểm tra cuối bước refactor).
- **Giới hạn:** Chưa triển khai feature engineering và huấn luyện XGBoost/RF trên dữ liệu thật.
