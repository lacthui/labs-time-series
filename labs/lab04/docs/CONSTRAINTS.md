# Constraints — Hợp đồng Chất lượng Lab 4

Cập nhật lần cuối: 2026-12-10 | Chủ sở hữu: Author

## 1. Floor (Bắt buộc luôn giữ)

- Không dùng emoji/icon trong code, log, markdown và notebook.
- Chia dữ liệu theo thứ tự thời gian `70% Train / 15% Val / 15% Test`, tuyệt đối không shuffle.
- `StandardScaler` chỉ `fit` trên tập Train; Val và Test chỉ `transform`.
- Không chạy full training cho LSTM nếu chưa pass **1-Batch Sanity Overfit Gate**.

## 2. Enforced with Numbers

| Chiều chất lượng | Quy tắc | Lệnh kiểm tra | Thời điểm chạy |
|---|---|---|---|
| Unit & Contract Tests | Toàn bộ test pass 100% | `pytest tests/ -q` | Cuối mỗi task |
| Anti-Leakage Gate | Scaler fit-on-train & ranh giới `70/15/15` sạch | `pytest tests/ -k leakage` | Mọi thay đổi `datasets/` |
| Sanity Overfit Gate (LSTM) | 1 mini-batch giảm MSE loss về sát 0 | `pytest tests/ -k sanity` | Trước khi train toàn tập |
