# Phân hệ Dữ liệu & Tiền xử lý L1 (`src/datasets/`)

## 1. Thông tin chung
- **Vị trí thư mục:** `src/datasets/`
- **Tầng kiến trúc:** `L1 Data` (chỉ phụ thuộc vào `src/utils/`).

## 2. Mục đích & Hợp đồng Giao tiếp
- Đảm nhận thu thập snapshot bất biến, kiểm định chất lượng, chia tập cố định ranh giới (Stratified / Group / Chronological), EDA chỉ trên Train, tiền xử lý có policy, kỹ nghệ đặc trưng nhân quả, train-only scaling và Dataset/DataLoader.
- **Input Contract:** Nguồn dữ liệu thô và `AppConfig`.
- **Output Contract:** Split manifest bất biến, `ScalerState` fit-on-train, tensor/batch đúng `shape` và `dtype`.

## 3. Cấu trúc Thành phần Đề xuất
- `collection.py`, `validation.py`, `splitting.py`, `eda.py`, `cleaning.py`, `features.py`, `scaling.py`, `dataset.py` (hoặc `windows.py` cho chuỗi thời gian).

## 4. Thảo luận Kỹ thuật & Quyết định Thiết kế
- **Design Rationale:** Tách `eda.py` và `cleaning.py` không gọi chéo nhau để buộc mọi can thiệp dữ liệu phải qua bước kiểm định và duyệt policy.
- **Ràng buộc Anti-Leakage:** Chia tập trước EDA; mọi thống kê (`mean`, `std`, `min`, `max`, `imputer`, `vocab`) chỉ fit trên phân vùng Train.
