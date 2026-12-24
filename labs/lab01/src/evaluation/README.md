# Phân hệ Đánh giá & Trực quan hóa L4 (`src/evaluation/`)

## 1. Thông tin chung
- **Vị trí thư mục:** `labs/lab01/src/evaluation/`
- **Tầng kiến trúc:** `L4 Evaluation & Pipeline Orchestration`.

## 2. Module Thực tế
- `plots.py`: Sinh 16 biểu đồ PNG chuẩn công bố bằng `matplotlib` (`Agg` backend an toàn trên headless/CI) và `seaborn`, gồm bộ biểu đồ Bài 1–5 và 2 biểu đồ phụ lục (`00_dataset_distribution_summary.png`, `02b_lag_scatter_plot.png`).
- `pipeline.py`: `run_lab01_pipeline(config_path)` — điều phối toàn bộ luồng Lab 1 từ `load_airpassengers` đến xuất `metrics/summary.json`, `plots/*.png`, `config.yaml`, `environment_snapshot.json`, `provenance.json` vào `outputs/runs/<run_id>/`.

## 3. Quy chuẩn Biểu đồ
- Dùng `bartlett_confint=False` trong `plot_acf()` khi kiểm định White Noise / Residual để dải phẳng 95% ($\pm 1.96/\sqrt{N}$) khớp đúng số liệu thống kê.
- Luôn gọi `plt.close(fig)` sau khi lưu PNG để tránh rò rỉ bộ nhớ.
