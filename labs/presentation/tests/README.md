# Bộ Kiểm thử Tự động (`tests/`)

## 1. Thông tin chung
- **Vị trí thư mục:** `tests/`
- **Công cụ:** `pytest`

## 2. Chiến lược Kiểm thử (TDD & Safety Gates)
- `test_config.py`: Kiểm tra nạp và xác thực bất biến cấu hình (`AppConfig`).
- `test_utils.py`: Kiểm tra atomic I/O, SHA256, `relpath_str`, seed cố định, `RunContext` bất biến và logger.
- `test_skeleton_integrity.py`: Kiểm toán khung `.agents/` (29 skills khớp `INDEX.md`, đủ 9 mục chuẩn, 0 emoji/icon).
- `test_init_project.py`: Kiểm tra script `scripts/init_project.py` sinh đúng cấu trúc Single-Project và Monorepo.

## 3. Lệnh chạy nhanh
```powershell
pytest tests/ -q
```
