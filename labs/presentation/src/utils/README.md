# Phân hệ Hạ tầng L0 (`src/utils/`)

## 1. Thông tin chung
- **Vị trí thư mục:** `src/utils/`
- **Tầng kiến trúc:** `L0 Foundation` (không phụ thuộc vào các phân hệ khác trong `src/`).

## 2. Mục đích & Hợp đồng Giao tiếp
- Cung cấp hạ tầng cấu hình, seed tái lập, I/O nguyên tử, cây Exception chuẩn, logging sạch và quản lý vòng đời run bất biến (`RunContext`).
- **Input Contract:** File YAML/JSON cấu hình, giá trị seed nguyên dương, đường dẫn artifact.
- **Output Contract:** Dataclass `AppConfig` đã kiểm định, `RunContext` với `environment_snapshot.json` và `provenance.json`.

## 3. Cấu trúc Thành phần
| Module | Điểm gọi chính | Vai trò |
|---|---|---|
| `config.py` | `load_config`, `validate_config` | Nạp và kiểm tra bất biến cấu hình |
| `seed.py` | `set_global_seed` | Cố định seed Python, NumPy, PyTorch, CUDA tại 1 điểm |
| `io.py` | `atomic_write`, `sha256_file`, `relpath_str` | Ghi file nguyên tử, kiểm tra băm và ẩn đường dẫn OS |
| `errors.py` | `ProjectError`, `LeakageError`, `ShapeError` | Phân cấp ngoại lệ tường minh |
| `provenance.py` | `create_run`, `capture_environment` | Tạo run bất biến và chụp thông số môi trường |
| `logging_utils.py` | `get_logger`, `StructuredJsonFormatter` | Log text ASCII và JSON có `requestId` / `entryPoint` |

## 4. Thảo luận Kỹ thuật & Quyết định Thiết kế
- **Design Rationale:** Tách riêng L0 để bất kỳ dự án SWE hay DS/AI nào cũng tái sử dụng ngay mà không kéo theo dependency nặng (NumPy/PyTorch được import tùy chọn trong `seed.py` và `provenance.py`).
- **Trade-offs:** Ghi nguyên tử thông qua file tạm + `os.replace` tăng nhẹ chi phí I/O nhưng loại bỏ hoàn toàn rủi ro file JSON/YAML bị cắt nửa chừng khi crash.
