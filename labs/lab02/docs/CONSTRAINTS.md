# Constraints — Hợp đồng Chất lượng Lab 2

Cập nhật lần cuối: 2026-12-10 | Chủ sở hữu: Author

## 1. Floor (Bắt buộc luôn giữ)

- Không dùng emoji/icon trong code, log, markdown và notebook.
- Không shuffle dữ liệu chuỗi thời gian khi chia `train (80%)` / `test (20%)`.
- Mọi giá trị ADF statistic, p-value, AIC, BIC, MAE, RMSE, MAPE phải trích xuất từ kết quả chạy thật.

## 2. Enforced with Numbers

| Chiều chất lượng | Quy tắc | Lệnh kiểm tra | Thời điểm chạy |
|---|---|---|---|
| Unit & Contract Tests | Toàn bộ test pass 100% | `pytest tests/ -q` | Cuối mỗi task |
| Anti-Leakage Gate | Chia chronological 80/20 không giao nhau | `pytest tests/ -k leakage` | Mọi thay đổi `datasets/` |
