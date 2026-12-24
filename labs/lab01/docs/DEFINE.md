# 1. PROJECT NAME

- **Official Project Name / Short Name:** lab01
- **Tên mô tả:** Lab 1 — Khám phá Chuỗi Thời Gian, ACF/PACF, White Noise, Decomposition & Chất lượng Dữ liệu
- **Domain:** Time-Series Exploratory Data Analysis (EDA) & Data Quality
- **Project Type:** Statistical Analysis, Decomposition & Visualization
- **Mô tả ngắn:** Thực hành 6 bài tập phân tích cấu trúc chuỗi thời gian (tự tương quan ACF/PACF đến 40 lags, kiểm tra White Noise 1000 điểm, phân rã STL/Classical, xử lý missing & outliers, trực quan hóa mùa vụ và báo cáo đánh giá tính khả thi dự báo).

---

# 2. PROBLEM

## 2.1. Current Situation (Hiện trạng)
Dữ liệu chuỗi thời gian thô thường chứa xu hướng (trend), tính mùa vụ (seasonality), nhiễu ngẫu nhiên (noise), giá trị thiếu (`NaN`) và điểm bất thường (`outliers`). Nếu đưa thẳng vào mô hình dự báo mà không phân tích cấu trúc và làm sạch, mô hình dễ học nhiễu hoặc cho kết quả sai lệch.

## 2.2. Pain Points (Điểm đau)
| Nhóm | Vấn đề |
|---|---|
| Kỹ sư / Nhà nghiên cứu | Khó phân biệt chuỗi có quy luật dự báo được hay chỉ là White Noise ngẫu nhiên |
| Dữ liệu | Có thể chứa giá trị thiếu, ngoại lai hoặc phương sai thay đổi theo thời gian (non-stationary) |

## 2.3. Impact (Tác động)
Cung cấp quy trình chuẩn để chẩn đoán cấu trúc chuỗi thời gian và làm sạch dữ liệu trước khi bước sang giai đoạn mô hình hóa (Lab 2–4).

---

# 3. TARGET USER

| Attribute | Description | Requirement |
|---|---|---|
| User Group | Sinh viên / Kỹ sư Data Science thực hành Lab 1 | Cần quy trình rõ ràng, tái lập được |
| Goals | Trả lời đầy đủ 6 bài tập phân tích & đánh giá khả năng dự báo | Đầy đủ biểu đồ, thống kê định lượng và kết luận |
| Interface | Python modules (`src/`) + Notebook Dual-Mode + `docs/walkthrough.md` | 0 emoji, hình ảnh lưu trữ và đọc kiểm chứng được |

---

# 4. INPUT / OUTPUT

## 4.1. Input Specification
- **Nguồn dữ liệu:**
  1. **AirPassengers:** Chuỗi hành khách hàng không theo tháng từ 01/1949 đến 12/1960 (144 quan sát, cột `Month`, `Passengers`), lưu cache tại `data/raw/airpassengers.csv` (hoặc tải từ nguồn chuẩn nếu chưa có).
  2. **Synthetic White Noise:** 1000 điểm phân phối chuẩn tắc $\mathcal{N}(0, 1)$ sinh bằng `numpy.random.default_rng(seed=42)`.
  3. **Corrupted Series (Giả lập chất lượng dữ liệu):** Bản sao từ chuỗi gốc được chèn có kiểm soát `missing_inject_count = 8` điểm `NaN` (không đặt ở index 0) và `outlier_inject_count = 3` điểm ngoại lai để kiểm thử `ffill`, `interpolate`, Z-score và IQR.
- **Cấu hình mặc định (`config/default_config.yaml`):**

| Tham số | Kiểu / Đơn vị | Giá trị Confirmed |
|---|---|---|
| `training.seed` | `int` | `42` |
| `domain_params.max_lags` | `int` (lags) | `40` |
| `domain_params.rolling_window` | `int` (months) | `12` |
| `domain_params.seasonal_period` | `int` (months) | `12` |
| `domain_params.white_noise_n` | `int` (points) | `1000` |
| `domain_params.confidence_alpha` | `float` | `0.05` (ngưỡng 95%) |
| `domain_params.zscore_threshold` | `float` | `3.0` |
| `domain_params.iqr_multiplier` | `float` | `1.5` |
| `domain_params.missing_inject_count` | `int` | `8` |
| `domain_params.outlier_inject_count` | `int` | `3` |

## 4.2. Output Specification
- **Artifacts theo lần chạy (`outputs/runs/<run_id>/`):**
  - `summary.json`: Toàn bộ số liệu định lượng của 6 bài tập (thống kê mô tả, số lag ACF/PACF vượt ngưỡng 95%, lag nổi bật nhất, kết quả `isna().sum()`, số outlier theo Z-score/IQR, thống kê residual).
  - `figures/*.png`:
    1. `01_airpassengers_overview.png` (Line chart toàn bộ chuỗi)
    2. `02_acf_pacf_airpassengers.png` (ACF & PACF đến 40 lags)
    3. `03_white_noise_vs_airpassengers_acf.png` (So sánh ACF White Noise vs AirPassengers kèm ngưỡng 95%)
    4. `04_decomposition_stl.png` & `04b_decomposition_classical.png` (4 thành phần: Observed, Trend, Seasonal, Residual)
    5. `05_data_quality_missing_outliers.png` (Trước và sau xử lý missing `ffill`/`interpolate` & đánh dấu outliers)
    6. `06_rolling_mean_std.png` (Rolling mean & rolling std `window=12`)
    7. `07_seasonal_monthly_plot.png` (Seasonal plot theo tháng)
    8. `08_seasonality_heatmap.png` (Heatmap `month x year`)
- **Báo cáo tổng hợp (Bài tập 6):** Trình bày đầy đủ 7 mục trong `docs/walkthrough.md` (Section 2 & 3).

---

# 5. CORE FEATURES & MODELS (Scope Boundary)

1. **Data Loader & White Noise Generator (Bài 1.1, Bài 2.1):** Nạp `AirPassengers` với `DatetimeIndex` chuẩn tần suất tháng và sinh chuỗi White Noise 1000 điểm.
2. **ACF/PACF & White Noise Analyzer (Bài 1.2–1.3, Bài 2.2–2.4):** Tính ACF/PACF đến 40 lags, ngưỡng tin cậy 95% ($\pm 1.96 / \sqrt{N}$), xác định các lag quan trọng nhất và đối chiếu định lượng White Noise vs AirPassengers.
3. **Time-Series Decomposer (Bài 3):** Phân rã chuỗi bằng `STL` và `classical decomposition` (Observed, Trend, Seasonal, Residual), kiểm tra tính dừng/white noise của phần dư.
4. **Data Quality Handler & Outlier Detector (Bài 4):** Kiểm tra `isna().sum()`, xử lý missing bằng `ffill` và `interpolate`, phát hiện outliers bằng `IQR` (theo lựa chọn `Z-score hoặc IQR` của đề; `Z-score` và Rolling mean/std được cài đặt hỗ trợ đối chiếu).
5. **Seasonality Visualizer & Report Pipeline (Bài 5 & 6):** Sinh đầy đủ biểu đồ trực quan hóa và xuất báo cáo JSON + Markdown trong `docs/walkthrough.md`.

*(Ngoài phạm vi: Huấn luyện mô hình dự báo ARIMA/SARIMA, XGBoost, LSTM — thuộc Lab 2–4.)*

---

# 6. EVALUATION CRITERIA

- **Chỉ số kiểm chứng định lượng:**
  - White Noise (`N=1000`): Tỷ lệ lag từ 1..40 vượt ngưỡng tin cậy 95% ($\pm 0.062$) xấp xỉ $\le 5\%$ (tối đa khoảng 2–3 lags ngẫu nhiên).
  - AirPassengers: Tồn tại tự tương quan mạnh ở lag 1 và các lag bội số 12 (`12, 24, 36`).
  - Data Quality: `isna().sum() == 0` sau cả 2 phương pháp `ffill` và `interpolate`; phát hiện được các điểm ngoại lai đã chèn.
- **Kiểm thử tự động:** `pytest tests/ -q` (trong `labs/lab01`) pass 100%, 0 emoji trong toàn bộ code và tài liệu.
