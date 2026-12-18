# Plan & Progress Tracking — lab02

## 1. Confirmed (Đã Chốt)

| ID | Quyết định | Tiến độ |
|---|---|---|
| C01 | Khởi tạo Lab 2 theo chuẩn Monorepo `time-series` cho `a10.csv` (ARIMA) và `airline-passengers.csv` (SARIMA, `s=12`) | Hoàn tất Spec M0 |

## 2. TBD — Nội dung Cần Làm rõ

- Lưu cache bản sao local của `a10.csv` và `airline-passengers.csv` trong `data/raw/` để đảm bảo chạy offline.

## 3. Nhật ký Milestone & Kiểm chứng

### Milestone M0 (Bootstrap & Spec Setup) — 2026-12-10
- **Phạm vi:** Khởi tạo cấu trúc `labs/lab02/` và hoàn tất bộ tài liệu đặc tả Section 1.
- **Kiểm chứng:** `pytest labs/lab02/tests/ -q` (chạy kiểm tra cuối bước refactor).
- **Giới hạn:** Chưa triển khai code ARIMA/SARIMA và chưa chạy thực nghiệm trên 2 dataset.
