# Mã nguồn Lab 1 (`src/`) — Kiến trúc Phân tầng Clean Architecture

Mã nguồn được tổ chức theo nguyên tắc phụ thuộc một chiều:

`utils (L0) <- datasets (L1) <- models (L2) <- predict (L3) <- evaluation (L4)`

## Danh mục Phân hệ Thực tế (Lab 1)
| Tầng | Phân hệ | Module thật | Vai trò trong Lab 1 |
|---|---|---|---|
| L0 | [utils/README.md](utils/README.md) | `config.py`, `seed.py`, `io.py`, `errors.py`, `provenance.py`, `logging_utils.py` | Cấu hình, seed cố định, atomic I/O, provenance, logging |
| L1 | [datasets/README.md](datasets/README.md) | `loader.py`, `quality.py` | Nạp `AirPassengers`, sinh White Noise, chèn lỗi & điền khuyết `ffill`/`interpolate` |
| L2 | [models/README.md](models/README.md) | `autocorr.py`, `decomposition.py`, `outliers.py` | Tính ACF/PACF, phân rã STL/Classical, rolling stats, Z-score & IQR |
| L2 | [training/README.md](training/README.md) | `__init__.py` | Chưa dùng ở Lab 1 (dành cho huấn luyện mô hình ở Lab 2–4) |
| L3 | [predict/README.md](predict/README.md) | `summary.py` | Tổng hợp toàn bộ số liệu định lượng 6 bài tập thành dictionary/JSON |
| L4 | [evaluation/README.md](evaluation/README.md) | `plots.py`, `pipeline.py` | Sinh 16 biểu đồ PNG chuẩn công bố và điều phối pipeline end-to-end |
