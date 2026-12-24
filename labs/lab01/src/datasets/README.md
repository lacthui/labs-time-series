# Phân hệ Dữ liệu & Chất lượng L1 (`src/datasets/`)

## 1. Thông tin chung
- **Vị trí thư mục:** `labs/lab01/src/datasets/`
- **Tầng kiến trúc:** `L1 Data` (chỉ phụ thuộc vào `src/utils/`).

## 2. Mục đích & Hợp đồng Giao tiếp
- Nạp và chuẩn hóa chuỗi `AirPassengers`, sinh chuỗi `White Noise` tái lập theo seed, và tạo/xử lý lỗi chất lượng dữ liệu giả lập cho Bài 4.
- **Module thực tế:**
  - `loader.py`: `load_airpassengers(path) -> pd.Series` (144 tháng, `DatetimeIndex` tăng dần), `generate_white_noise(n=1000, seed=42) -> pd.Series`.
  - `quality.py`: `inject_missing_and_outliers(series, missing_count=8, outlier_count=3, seed=42)`, `count_missing(series) -> int`, `impute_missing(series, method)`.

## 3. Thảo luận Kỹ thuật & Quyết định Thiết kế
- **Tránh index 0 khi chèn `NaN`:** Đảm bảo phương pháp `ffill` luôn có giá trị quá khứ hợp lệ để điền khuyết.
- **Không sửa dữ liệu gốc:** `impute_missing` luôn thao tác trên bản sao để giữ nguyên chuỗi đầu vào cho đối chiếu Trước/Sau.
