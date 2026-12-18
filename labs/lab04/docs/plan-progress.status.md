# Plan & Progress Tracking — lab04

## 1. Confirmed (Đã Chốt)

| ID | Quyết định | Tiến độ |
|---|---|---|
| C01 | Khởi tạo Lab 4 theo chuẩn Monorepo `time-series` cho Electricity Load + Weather (VAR, XGBoost, LSTM, Walk-forward) | Hoàn tất Spec M0 |

## 2. TBD — Nội dung Cần Làm rõ

- Xác nhận file dữ liệu `Electricity Load + Weather` (UCI / CSV ghép sẵn 4 cột `load`, `temperature`, `humidity`, `wind_speed`) và nguồn `METR-LA`/`PEMS-BAY` trong `labs/lab04/data/raw/`.

## 3. Nhật ký Milestone & Kiểm chứng

### Milestone M0 (Bootstrap & Spec Setup) — 2026-12-10
- **Phạm vi:** Khởi tạo cấu trúc `labs/lab04/` và hoàn tất bộ tài liệu đặc tả Section 1.
- **Kiểm chứng:** `pytest labs/lab04/tests/ -q` (chạy kiểm tra cuối bước refactor).
- **Giới hạn:** Chưa triển khai code VAR/XGBoost/LSTM và chưa chạy Walk-forward Validation trên dữ liệu thật.
