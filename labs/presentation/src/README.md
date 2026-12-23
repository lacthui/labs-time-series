# Mã nguồn (`src/`) — Kiến trúc Phân tầng Clean Architecture

Mã nguồn được tổ chức theo nguyên tắc phụ thuộc một chiều để tách biệt hạ tầng, dữ liệu/nghiệp vụ, mô hình và đánh giá:

`utils (L0) <- datasets (L1) <- models & training (L2) <- predict (L3)` | `evaluation (L4)` độc lập đọc kết quả đầu ra.

## Danh mục Phân hệ
| Tầng | Phân hệ | Vai trò |
|---|---|---|
| L0 | [utils/README.md](utils/README.md) | Cấu hình, seed cố định, atomic I/O, checksum, cây Exception, provenance, logging |
| L1 | [datasets/README.md](datasets/README.md) | Nạp dữ liệu, validation, chia tập chống leakage, EDA, preprocessing, features |
| L2 | [models/README.md](models/README.md) | Kiến trúc baseline & mô hình lõi (hoặc domain entities) |
| L2 | [training/README.md](training/README.md) | Vòng lặp huấn luyện, sanity overfit, checkpointing, tuning |
| L3 | [predict/README.md](predict/README.md) | Suy luận, rollout, alignment hoặc API service |
| L4 | [evaluation/README.md](evaluation/README.md) | Metrics chuẩn theo domain và hàm vẽ biểu đồ trả về `fig` |
