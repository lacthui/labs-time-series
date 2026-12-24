# DESIGN — Kiến trúc Kỹ thuật Lab 1

## 1. Kiến trúc Phân tầng (Clean Architecture L0–L4)

Phụ thuộc một chiều từ tầng cao xuống tầng thấp (`L4 -> L3 -> L2 -> L1 -> L0`). Cấm tầng thấp import ngược tầng cao.

```mermaid
flowchart TB
  L4["L4 Evaluation: plots.py, pipeline.py"] --> L3["L3 Predict / Summary: summary.py"]
  L3 --> L2["L2 Models / Analytics: autocorr.py, decomposition.py, outliers.py"]
  L2 --> L1["L1 Datasets: loader.py, quality.py"]
  L1 --> L0["L0 Utils: config.py, seed.py, io.py, provenance.py, errors.py"]
  L4 --> L0
```

| Tầng | Module | Chữ ký & Trách nhiệm Chính |
|---|---|---|
| **L0** | `src/utils/config.py`, `seed.py`, `io.py`, `provenance.py` | *(Đã có)* Đọc `config/default_config.yaml`, cố định `seed=42`, ghi JSON/YAML, tạo thư mục `outputs/runs/<run_id>/`. |
| **L1** | `src/datasets/loader.py` | `load_airpassengers(path: Path \| None = None) -> pd.Series`: Đọc/cache AirPassengers với `DatetimeIndex` tăng dần.<br>`generate_white_noise(n: int = 1000, seed: int = 42) -> pd.Series`: Sinh chuỗi chuẩn tắc $\mathcal{N}(0, 1)$. |
| **L1** | `src/datasets/quality.py` | `inject_missing_and_outliers(series: pd.Series, missing_count: int = 8, outlier_count: int = 3, seed: int = 42) -> tuple[pd.Series, dict]`: Tạo chuỗi giả lập lỗi kèm ground-truth indices.<br>`count_missing(series: pd.Series) -> int`: Trả về `int(series.isna().sum())`.<br>`impute_missing(series: pd.Series, method: Literal["ffill", "interpolate"]) -> pd.Series`: Xử lý missing không biến đổi dữ liệu gốc. |
| **L2** | `src/models/autocorr.py` | `compute_acf_pacf(series: pd.Series, nlags: int = 40, alpha: float = 0.05) -> AutocorrResult`: Tính ACF, PACF, ngưỡng 95% ($\pm 1.96/\sqrt{N}$) và các lag vượt ngưỡng (loại lag 0). |
| **L2** | `src/models/decomposition.py` | `decompose_series(series: pd.Series, method: Literal["stl", "classical"] = "stl", model: Literal["additive", "multiplicative"] = "multiplicative", period: int = 12) -> DecomposeResult`: Trả về `observed, trend, seasonal, residual` và thống kê phần dư (mean, std, ACF max lag). |
| **L2** | `src/models/outliers.py` | `compute_rolling_stats(series: pd.Series, window: int = 12) -> pd.DataFrame`: Trả về cột `rolling_mean`, `rolling_std`.<br>`detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series` (boolean mask).<br>`detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> pd.Series` (boolean mask). |
| **L3** | `src/predict/summary.py` | `build_lab01_summary(...) -> dict`: Hợp nhất kết quả định lượng của cả 6 bài tập thành dictionary chuẩn để xuất JSON và đối chiếu báo cáo. |
| **L4** | `src/evaluation/plots.py` | Bộ hàm vẽ & lưu 8 biểu đồ chuẩn (`01`..`08`) vào `figures_dir` bằng `matplotlib` (`Agg` backend an toàn headless) + `seaborn`. |
| **L4** | `src/evaluation/pipeline.py` | `run_lab01_pipeline(config_path: Path \| str = "config/default_config.yaml") -> Path`: Điều phối toàn bộ Lab 1, lưu `summary.json` và `figures/*.png` vào `outputs/runs/<run_id>/`. |

---

## 2. Luồng Dữ liệu Chính

1. **Load & Index:** Nạp `AirPassengers` -> parse cột `Month` sang `DatetimeIndex` -> `sort_index()` -> kiểm tra đơn điệu thời gian.
2. **ACF/PACF & White Noise:** Tính `acf` & `pacf` (`nlags=40`) cho `AirPassengers` và `White Noise (N=1000)` -> tính ngưỡng $\pm 1.96/\sqrt{N}$ -> đếm số lag vượt ngưỡng.
3. **Decomposition:** Chạy `STL(period=12)` và `seasonal_decompose(model="multiplicative", period=12)` -> trích xuất 4 thành phần -> kiểm tra xem `residual` có tính chất gần White Noise không.
4. **Data Quality:** Tạo bản sao bị chèn `8` giá trị `NaN` (tránh index 0) và `3` điểm outlier -> kiểm tra `isna().sum()` -> điền khuyết bằng `ffill` và `interpolate` -> phát hiện outlier bằng Rolling mean/std, Z-score (`|z| > 3.0`) và IQR (`1.5 * IQR`).
5. **Visualization & Report:** Sinh toàn bộ biểu đồ (Line, Rolling `window=12`, Seasonal monthly plot, Heatmap `month x year`) và tổng hợp vào `summary.json` + `docs/walkthrough.md`.

---

## 3. Kế hoạch Task Breakdown & Hợp đồng Kiểm thử (TDD)

| Task | Phạm vi Bài tập | Module triển khai | Test kiểm chứng (`tests/`) | Tiêu chí Pass |
|---|---|---|---|---|
| **T1** | Bài 1.1, Bài 2.1 | `src/datasets/loader.py` | `tests/test_loader.py` | `len(air) == 144`, `DatetimeIndex` tăng dần; `len(wn) == 1000`, tái lập theo `seed=42`. |
| **T2** | Bài 1.2–1.3, Bài 2.2–2.4 | `src/models/autocorr.py` | `tests/test_autocorr.py` | `len(acf) == 41` (lag 0..40); White Noise có $\le 5\%$ lag vượt ngưỡng 95%; AirPassengers có lag 1 và 12 vượt ngưỡng. |
| **T3** | Bài 3 | `src/models/decomposition.py` | `tests/test_decomposition.py` | `STL` tái tạo đúng `observed ≈ trend + seasonal + residual`; `classical multiplicative` tái tạo đúng tích 3 thành phần. |
| **T4** | Bài 4 | `src/datasets/quality.py`, `src/models/outliers.py` | `tests/test_quality.py` | Chèn đúng `8` NaN -> sau `ffill` và `interpolate` `isna().sum() == 0`; Z-score và IQR bắt được các outlier đã chèn. |
| **T5** | Bài 5 | `src/predict/summary.py`, `src/evaluation/plots.py`, `src/evaluation/pipeline.py` | `tests/test_pipeline.py` | Chạy end-to-end tạo `summary.json` và đủ các file `.png` trong `outputs/runs/<run_id>/`. |
| **T6** | Bài 6 | `notebooks/lab01_eda.ipynb`, `docs/walkthrough.md` | Chạy notebook Dual-Mode + kiểm tra zero-emoji | Đầy đủ kết quả thực đo, hình ảnh và báo cáo 7 mục trong `docs/walkthrough.md` (Section 2 & 3). |

---

## 4. Rủi ro Kỹ thuật & Biện pháp Phòng ngừa

- **Rủi ro chọn sai mô hình phân rã (Additive vs Multiplicative):** `AirPassengers` có biên độ dao động mùa vụ tăng theo mức trung bình (trend). Giải pháp: ưu tiên `STL` (hoặc `classical` với `model="multiplicative"`), đồng thời so sánh phần dư để chứng minh `multiplicative`/`STL` loại bỏ mùa vụ sạch hơn `additive`.
- **Rủi ro `ffill` bỏ sót `NaN` ở đầu chuỗi:** Nếu `NaN` rơi đúng vào vị trí `0`, `ffill` không có giá trị quá khứ để điền. Giải pháp: hàm `inject_missing_and_outliers` luôn chọn vị trí `>= 1`; trong `impute_missing(method="ffill")`, kiểm tra rõ hành vi biên hoặc tài liệu hóa.
- **Rủi ro lỗi GUI backend trên Windows/CI khi vẽ Matplotlib:** Giải pháp: ép `matplotlib.use("Agg")` ở tầng `plots.py` trước khi import `pyplot` và luôn gọi `plt.close(fig)` sau khi lưu file để tránh rò rỉ bộ nhớ.
