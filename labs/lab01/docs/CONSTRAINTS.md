# Constraints — Hợp đồng Chất lượng Lab 1

Cập nhật lần cuối: 2026-12-10 | Chủ sở hữu: Author

## 1. Floor (Bắt buộc luôn giữ)

- Không dùng emoji/icon trong code, log, markdown và notebook.
- Không để lại stub (`NotImplementedError`, `TODO` chặn luồng) hoặc `@pytest.mark.skip`.
- Mọi kết luận ACF/PACF, White Noise, Decomposition và Data Quality phải trích xuất từ kết quả chạy thật.

## 2. Enforced with Numbers

| Chiều chất lượng | Quy tắc | Lệnh kiểm tra | Thời điểm chạy |
|---|---|---|---|
| Unit & Contract Tests | Toàn bộ test pass 100% | `pytest tests/ -q` | Cuối mỗi task |
| Data Quality Gate | `isna().sum() == 0` sau khi xử lý missing | `pytest tests/ -k quality` | Mọi thay đổi `datasets/` |
