# Phân hệ Tổng hợp Kết quả L3 (`src/predict/`)

## 1. Thông tin chung
- **Vị trí thư mục:** `labs/lab01/src/predict/`
- **Tầng kiến trúc:** `L3 Summary` (Lab 1 là bài EDA/thống kê, chưa chạy suy luận mô hình dự báo).

## 2. Module Thực tế
- `summary.py`: `build_lab01_summary(...) -> dict` — hợp nhất toàn bộ số liệu định lượng của 6 bài tập (EDA, ACF/PACF, White Noise, STL/Classical, Data Quality, danh sách 16 biểu đồ và kết luận tính phù hợp dự báo) để xuất `summary.json`.

## 3. Ghi chú Mở rộng
- Các thành phần suy luận mô hình / rollout sẽ được triển khai ở các lab sau (Lab 2–4).
