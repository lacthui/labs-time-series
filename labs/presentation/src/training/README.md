# Phân hệ Huấn luyện & Tối ưu L2 (`src/training/`)

## 1. Thông tin chung
- **Vị trí thư mục:** `src/training/`
- **Tầng kiến trúc:** `L2 Training` (phụ thuộc `src/utils/`, `src/datasets/`, `src/models/`).

## 2. Mục đích & Hợp đồng Giao tiếp
- Điều phối vòng lặp huấn luyện chuẩn (optimizer, scheduler, AMP, gradient clipping, early stopping), bài test 1-batch sanity overfit, lưu/nạp checkpoint nguyên tử kèm SHA256 và tối ưu siêu tham số có ngân sách (`BudgetGuard`).
- **Input Contract:** Model, DataLoaders (Train/Val), `TrainingConfig` và `RunContext`.
- **Output Contract:** Checkpoint tốt nhất theo validation, lịch sử loss/metric từng epoch và trial log bất biến.

## 3. Cấu trúc Thành phần Đề xuất
- `runtime.py`, `checkpoint.py`, `trainer.py`, `tuning.py`.

## 4. Thảo luận Kỹ thuật & Quyết định Thiết kế
- **Design Rationale:** Chọn cấu hình tốt nhất chỉ bằng validation; tập Test được khóa đến bước đánh giá cuối ở L3/L4.
- **Ràng buộc:** Hỗ trợ kiểm tra save/load parity để bảo đảm trọng số nạp lại cho cùng kết quả dự đoán.
