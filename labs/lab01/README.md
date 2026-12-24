# Lab 1 — Khám phá Chuỗi Thời Gian, ACF/PACF, White Noise, Decomposition & Chất lượng Dữ liệu

> **Mục tiêu:** Thực hành 6 bài tập nền tảng EDA và kiểm định chất lượng dữ liệu chuỗi thời gian trước khi mô hình hóa dự báo (Lab 2–4).  
> **Dữ liệu & Stack:** `AirPassengers` (144 tháng: `1949-01` -> `1960-12`), `White Noise` (`N=1000`, `seed=42`) | Python `>=3.10`, `pandas`, `numpy`, `statsmodels`, `matplotlib`, `seaborn`, `pytest`.  
> **Run xuất bản hiện tại:** `run_20261217T010539Z` ([summary.json](outputs/published/lab01/metrics/summary.json)).

---

## 1. Cấu trúc Dự án Thực tế

```text
labs/lab01/
|-- config/                     # default_config.yaml, publication.json, workflow.json
|-- docs/
|   |-- DEFINE.md               # Đặc tả yêu cầu, Input/Output và tiêu chí nghiệm thu
|   |-- DESIGN.md               # Kiến trúc phân tầng L0-L4 và hợp đồng hàm
|   |-- DESCRIPTION.md          # Nguyên văn đề bài Lab 1
|   |-- CONSTRAINTS.md          # Ngưỡng chất lượng và quy tắc zero-emoji
|   |-- plan-progress.status.md # Tiến độ, nhật ký thảo luận và danh mục 16 biểu đồ
|   |-- viva_qa.md              # 12 câu ôn tập + 23 câu hỏi phản biện kèm checklist
|   +-- walkthrough.md          # Báo cáo sống (Section 1-3)
|-- notebooks/
|   +-- lab01_eda.ipynb         # Notebook Dual-Mode (view/train) đã có output
|-- outputs/published/lab01/    # summary.json, config.yaml, provenance.json, 16 PNG
|-- report/
|   +-- index.html              # Báo cáo HTML full-width Tiếng Việt
|-- scripts/
|   |-- generate_html_report.py # Sinh report/index.html từ outputs/published/
|   +-- publish_artifacts.py    # Xuất bản run được chọn sang outputs/published/
|-- src/                        # Mã nguồn phân tầng L0-L4
|-- tests/                      # Unit tests (16/16 pass)
+-- requirements.txt
```

---

## 2. Luồng Thực thi (Pipeline Flowchart)

```mermaid
flowchart TD
    A["L1 Datasets: loader.py, quality.py"] --> B["L2 Analytics: autocorr.py, decomposition.py, outliers.py"]
    B --> C["L3 Summary: summary.py"]
    C --> D["L4 Evaluation: plots.py (16 PNG), pipeline.py"]
    D --> E["outputs/published/lab01/ -> report/index.html & lab01_eda.ipynb"]
```

---

## 3. Xem Kết quả Ngay sau khi Clone

- Đọc báo cáo kỹ thuật sống tại [docs/walkthrough.md](docs/walkthrough.md) và đặc tả tại [docs/DEFINE.md](docs/DEFINE.md) / [docs/DESIGN.md](docs/DESIGN.md).
- Ôn tập và phản biện tại [docs/viva_qa.md](docs/viva_qa.md).
- Mở báo cáo trực quan tại [report/index.html](report/index.html) hoặc notebook [notebooks/lab01_eda.ipynb](notebooks/lab01_eda.ipynb) ở chế độ `MODE="view"`.

---

## 4. Cài đặt Môi trường & Vận hành

Xem yêu cầu Python và thư viện trong [requirements.txt](requirements.txt). Chạy từ thư mục `labs/lab01/`:

```powershell
python -m src.evaluation.pipeline
python scripts/generate_html_report.py
pytest tests/ -q
```

---

## 5. Kết quả Chính Thực đo (`run_20261217T010539Z`)

| Hạng mục | Kết quả thực đo |
|---|---|
| Dataset `AirPassengers` | `144` tháng (`1949-01-01` -> `1960-12-01`), `Min=104`, `Max=622`, `Mean=280.30`, `Std=119.97`, `0` NaN |
| `ACF/PACF` (`nlags=40`) | Ngưỡng phẳng 95%: `+/-0.1633`; `40/40` lags ACF vượt ngưỡng; `ACF(1)=0.948`, `ACF(12)=0.760` |
| `White Noise` (`N=1000, seed=42`) | `Mean=-0.0289`, `Std=0.9892`, ngưỡng 95%: `+/-0.0620`; `1/40` (`2.5%`) lag vượt ngưỡng |
| `STL` vs `Classical Mult.` | Phần dư STL vượt ngưỡng `16.7%` lags (`mean=0.2741, std=6.9164`) vs Classical `62.5%` (`mean=1.0004, std=0.0354`) |
| `Data Quality` (Bài 4) | Giả lập `8` NaN & `3` outliers (`>850`); IQR `1.5x` bắt `3/3` outliers trước -> `ffill` & `interpolate` đạt `0` NaN |
| Đánh giá dự báo | Rất phù hợp để dự báo (Trend tăng mạnh + mùa vụ `s=12` rõ rệt; đỉnh tháng 7–8, đáy tháng 11) |

*(Chi tiết đầy đủ xem tại [docs/walkthrough.md](docs/walkthrough.md) và [outputs/published/lab01/metrics/summary.json](outputs/published/lab01/metrics/summary.json).)*

---

## 6. Artifacts & Giới hạn

- **Git tracking:** Lưu mã nguồn, cấu hình, tests, notebook có output, `report/index.html` và evidence nhẹ trong `outputs/published/lab01/`.
- **Local / Ngoài Git:** Dữ liệu thô tải về (`data/`), toàn bộ run gốc (`outputs/runs/<run_id>/`) và `internal_changes.md`.
- **Giới hạn:** `STL` của `statsmodels` mặc định là mô hình cộng tính; với `AirPassengers` có phương sai tăng theo Trend, cần dùng biến đổi `log` (`Log-STL` ở phân tích mở rộng hoặc mô hình `SARIMA` ở Lab 2).
