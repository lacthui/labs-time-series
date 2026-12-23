# Phân hệ Suy luận & Giao diện Dịch vụ L3 (`src/predict/`)

## 1. Thông tin chung
- **Vị trí thư mục:** `src/predict/`
- **Tầng kiến trúc:** `L3 Serving / Inference` (phụ thuộc `src/utils/`, `src/datasets/`, `src/models/`, `src/training/`).

## 2. Mục đích & Hợp đồng Giao tiếp
- Chạy suy luận từ checkpoint đã huấn luyện, thực hiện rollout/backtest chuẩn hóa trên cùng cohort và cung cấp dịch vụ FastAPI / hàm suy luận cho `app.py`.
- **Input Contract:** Checkpoint hợp lệ, `ScalerState`/tokenizer từ Train, payload đầu vào đã validate schema.
- **Output Contract:** Kết quả dự đoán đã nghịch đảo chuẩn hóa về đơn vị gốc (kèm thời gian suy luận `ms`).

## 3. Cấu trúc Thành phần Đề xuất
- `forecaster.py`, `alignment.py` (`assert_common_cohort`), `api.py` (FastAPI `/health`, `/metadata`, `/predict`).

## 4. Thảo luận Kỹ thuật & Quyết định Thiết kế
- **Design Rationale:** Nạp trọng số một lần khi khởi tạo dịch vụ và gọi trực tiếp hàm tiền xử lý từ `src/datasets/` để loại bỏ train/serve skew.
- **Ràng buộc:** Kiểm tra `torch.inference_mode()` khi chạy mô hình PyTorch.
