# Constraints — Hợp đồng Chất lượng Lab 3

Cập nhật lần cuối: 2026-12-10 | Chủ sở hữu: Author

## 1. Floor (Bắt buộc luôn giữ)

- Không dùng emoji/icon trong code, log, markdown và notebook.
- Mọi lag và rolling feature phải nhân quả (`shift(k)` với `k >= 1`), không rò rỉ giá trị tương lai `y_t` vào `X_t`.
- Không dùng `KFold` ngẫu nhiên; chỉ dùng chronological split hoặc `TimeSeriesSplit`.

## 2. Enforced with Numbers

| Chiều chất lượng | Quy tắc | Lệnh kiểm tra | Thời điểm chạy |
|---|---|---|---|
| Unit & Contract Tests | Toàn bộ test pass 100% | `pytest tests/ -q` | Cuối mỗi task |
| Anti-Leakage Gate | Lag & rolling tính nhân quả, `TimeSeriesSplit` không giao nhau | `pytest tests/ -k leakage` | Mọi thay đổi `datasets/` |
