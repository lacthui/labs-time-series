# Plan & Progress Tracking — lab01

## 1. Confirmed (Đã Chốt)

| ID | Quyết định | Tiến độ |
|---|---|---|
| C01 | Đặc tả đầy đủ Lab 1 (`DESCRIPTION.md`, `DEFINE.md`, `DESIGN.md`, `CONSTRAINTS.md`) | Hoàn tất |
| C02 | Triển khai 6 Task (`T1`–`T6`) theo Clean Architecture L0–L4, Notebook Dual-Mode & HTML Report | Hoàn tất |

## 2. Nhật ký Milestone & Kiểm chứng

### Milestone M1 (Lab 1 Implementation, Notebook & HTML Report) — 2026-12-13
- **Phạm vi:** Hoàn thiện `src/datasets/{loader,quality}.py`, `src/models/{autocorr,decomposition,outliers}.py`, `src/predict/summary.py`, `src/evaluation/{plots,pipeline}.py`, `notebooks/lab01_eda.ipynb`, `report/index.html` và `walkthrough.md` Section 2–3.
- **Kiểm chứng:** `pytest labs/lab01/tests/ -q` (**16 passed**), chạy pipeline tạo `run_20261213T035501Z`, publish sang `outputs/published/lab01/`, execute notebook `lab01_eda.ipynb` và sinh `report/index.html`.
- **Giới hạn:** Dữ liệu thiếu/outlier ở Bài 4 được kiểm thử bằng phép chèn có kiểm soát trên bản sao của AirPassengers vì chuỗi gốc sạch `0` NaN.

### Milestone M0 (Bootstrap & Full Spec Breakdown) — 2026-12-13
- **Phạm vi:** Hoàn thiện đặc tả chi tiết `DEFINE.md`, `DESIGN.md` và `walkthrough.md` Section 1.
- **Kiểm chứng:** `pytest labs/lab01/tests/ -q` (**9 passed**).
