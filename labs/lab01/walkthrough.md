# Walkthrough — Lab 1: Khám phá, ACF/PACF, White Noise, Decomposition & Chất lượng Dữ liệu

---

## Section 1 — Spec & Baseline Setup (Mục 1.0)

### 1.0. Tóm tắt Hiểu đề & Hợp đồng Thực thi
- **Bài toán:** Thực hành 6 bài tập phân tích cấu trúc chuỗi thời gian và kiểm định chất lượng dữ liệu trước khi mô hình hóa dự báo (ACF/PACF 40 lags, White Noise 1000 điểm, STL/Classical Decomposition, Missing & Outliers, trực quan hóa mùa vụ và báo cáo đánh giá).
- **Dữ liệu & Tham số chuẩn (`config/default_config.yaml`):**
  - `AirPassengers`: 144 quan sát theo tháng (`1949-01-01` đến `1960-12-01`), `DatetimeIndex` tăng dần.
  - `Synthetic White Noise`: `N = 1000`, $\mathcal{N}(0, 1)$, `seed = 42`.
  - Tham số: `max_lags = 40`, `rolling_window = 12`, `seasonal_period = 12`, `confidence_alpha = 0.05`, `zscore_threshold = 3.0`, `iqr_multiplier = 1.5`.
- **Mốc Baseline & Ngưỡng chấp nhận:**
  - White Noise: tỷ lệ lag 1..40 vượt ngưỡng 95% ($\pm 1.96/\sqrt{1000} \approx \pm 0.062$) xấp xỉ $\le 5\%$.
  - Data Quality: `isna().sum() == 0` sau `ffill` và `interpolate`.

---

## Section 2 — Methods & Experiment Changelog

### 2.1. Run Thực nghiệm Chuẩn (`run_20261213T065158Z`)
- **Command:** `python -m src.evaluation.pipeline` (trong `labs/lab01/`)
- **Artifacts xuất bản:** `outputs/published/lab01/metrics/summary.json`, `outputs/published/lab01/plots/*.png` (11 biểu đồ), Notebook `notebooks/lab01_eda.ipynb` (Dual-Mode, đã execute đầy đủ output) và báo cáo trực quan `report/index.html`.

### 2.2. Diễn giải Hình ảnh & Số liệu Thực đo
- **Phân phối & Lag Plot (`00_dataset_distribution_summary.png`, `02b_lag_scatter_plot.png`):**
  - Phân phối `AirPassengers` lệch phải nhẹ (`Mean = 280.3 > Median = 265.5`), chuỗi gốc sạch không có outlier (`Min = 104`, `Max = 622`).
  - Lag Plot cho thấy tương quan tuyến tính rất mạnh tại lag 1 (`r = 0.960`) và đặc biệt chặt tại lag 12 (`r = 0.991`).
- **ACF/PACF & White Noise (`03_white_noise_vs_airpassengers_acf.png`):**
  - `White Noise (N=1000)`: `mean = -0.0289`, `std = 0.9892`, ngưỡng tin cậy 95% là `+/-0.0620`. Chỉ có **1/40 lag (`2.5%`, tại lag 1)** vượt nhẹ ngưỡng; 39 lag còn lại nằm gọn trong dải 95%.
  - `AirPassengers (N=144)`: Ngưỡng 95% là `+/-0.1633`. **40/40 lags ACF** đều vượt ngưỡng 95%, giảm chậm theo xu hướng và nổi bật ở **lag 1 (`ACF = 0.9480`)** cùng đỉnh tuần hoàn **lag 12 (`ACF = 0.7604`)**, lag 24, lag 36. PACF cắt mạnh sau lag 1–2 và các lag quanh chu kỳ 12 (`9, 10, 11, 13`).
  - *5 dòng phân biệt White Noise vs AirPassengers:* (1) White Noise có tự tương quan gần 0 ở mọi độ trễ, chỉ tối đa ~5% lag vượt ngẫu nhiên dải 95%; (2) AirPassengers có tự tương quan rất cao (`0.948` tại lag 1) và suy giảm chậm; (3) White Noise không có cấu trúc tuần hoàn lặp lại; (4) AirPassengers lộ rõ đỉnh chu kỳ mỗi 12 tháng (lag 12, 24, 36); (5) Do đó White Noise không dự báo được từ quá khứ, còn AirPassengers giàu quy luật để mô hình hóa.
- **Phân rã chuỗi (`04_decomposition_stl.png`, `04b_decomposition_classical.png`):**
  - `STL`: Trend tăng đều từ `122.55` lên `500.71`; biên độ mùa vụ `250.86`; phần dư có `mean = 0.2741`, `std = 6.9164` và tỷ lệ ACF vượt ngưỡng giảm mạnh xuống `16.7%` (so với `62.5%` ở classical multiplicative khi không robust). Biên độ mùa vụ mở rộng theo mức trend -> bản chất nhân (multiplicative).
- **Chất lượng dữ liệu (`05_data_quality_missing_outliers.png`):**
  - Chèn `8` điểm `NaN` và `3` điểm outlier (`1955-05-01`, `1957-03-01`, `1960-08-01`).
  - Sau `ffill` và `time interpolate`, cả hai phương pháp đều đưa missing về **`0`** (`ffill` tạo bậc thang ngang, `interpolate` nối tuyến tính mượt theo xu hướng).
  - Cả `Z-score (|z|>3.0)` và `IQR (1.5*IQR)` đều phát hiện chính xác **`3/3`** outlier giả lập.
- **Trực quan hóa mùa vụ (`06_rolling_mean_std.png`, `07_seasonal_monthly_plot.png`, `08_seasonality_heatmap.png`):**
  - Rolling mean và rolling std (`window=12`) cùng tăng dần theo thời gian -> khẳng định chuỗi **không dừng** cả về kỳ vọng lẫn phương sai.
  - Seasonal plot và Heatmap `month x year` cho thấy màu đậm dần từ trái sang phải (1949 -> 1960) và đạt đỉnh ổn định vào **tháng 7–8** hàng năm, đáy vào **tháng 11**.

---

## Section 3 — Results, Diagnostics & Final Technical Report (Bài tập 6)

| Hạng mục (Bài tập 6) | Kết luận Thực đo |
|---|---|
| 1. Mô tả dataset | `AirPassengers`: 144 quan sát theo tháng (`1949-01-01` -> `1960-12-01`), min `104`, max `622`, mean `280.30`, std `119.97`. |
| 2. Kiểm tra ACF/PACF | Tự tương quan rất mạnh (`40/40` lags ACF vượt 95%), mạnh nhất tại lag `1` (`0.948`) và lag mùa vụ `12` (`0.760`). |
| 3. Kiểm tra White Noise | White Noise 1000 điểm chỉ có `1/40` (`2.5%`) lag vượt 95%, trái ngược hoàn toàn với cấu trúc có nhớ dài của AirPassengers. |
| 4. Phân rã chuỗi | Xu hướng tăng mạnh dài hạn (`122.55 -> 500.71`), mùa vụ chu kỳ 12 tháng rất mạnh và biên độ tăng theo trend. |
| 5. Chất lượng dữ liệu | Dữ liệu gốc sạch (`0` NaN). Khi giả lập `8` NaN và `3` outliers, `ffill`/`interpolate` khôi phục `0` NaN và Z-score/IQR bắt đủ `3/3` outliers. |
| 6. Ý nghĩa trực quan hóa | Rolling stats chứng minh chuỗi không dừng; Heatmap & Seasonal plot xác định rõ đỉnh du lịch hè (tháng 7–8). |
| 7. Kết luận dự báo | **RẤT PHÙ HỢP ĐỂ DỰ BÁO:** Chuỗi chứa tín hiệu Trend + Seasonality rõ ràng, không phải White Noise. Khi sang Lab 2, cần áp dụng log-transform/sai phân thường (`d=1`) + sai phân mùa vụ (`D=1, s=12`) và mô hình SARIMA. |

### 3.2. Giải đáp 12 Câu hỏi Lý thuyết & Phân tích Lab 1
1. **Tự tương quan (Autocorrelation):** Đo tương quan tuyến tính giữa $y_t$ và $y_{t-k}$, giúp nhận diện tính có nhớ, xu hướng và mùa vụ.
2. **ACF vs PACF & Lag quan trọng:** ACF đo cả tương quan gián tiếp, PACF đo tương quan trực tiếp sau khi khử lag trung gian; lag quan trọng là lag vượt dải tin cậy 95% (lag 1 `0.948`, lag 12 `0.760`).
3. **White Noise & Cách nhận biết:** Chuỗi ngẫu nhiên $\\mu=0$, $\\sigma^2$ hằng, độc lập; nhận biết khi $\\ge 95\\%$ lag ACF nằm trong dải tin cậy 95% (White Noise `N=1000` chỉ vượt `1/40 = 2.5%`).
4. **White Noise có dự báo được không?** Không, vì quá khứ độc lập hoàn toàn với tương lai (`ACF ~ 0`).
5. **Thành phần phân rã:** `Observed`, `Trend` (xu hướng dài hạn), `Seasonal` (chu kỳ lặp 12 tháng), `Residual` (nhiễu còn lại).
6. **Cộng vs Nhân:** Cộng giả định biên độ mùa vụ không đổi; Nhân có biên độ mùa vụ tăng theo Trend (phù hợp với `AirPassengers`).
7. **3 lỗi chất lượng phổ biến:** Missing values (`NaN`), Outliers (gai bất thường), và sai/thiếu/trùng mốc `DatetimeIndex`.
8. **Xử lý Missing:** `ffill`, `bfill` (cục bộ đầu chuỗi) và `interpolate` (`time`/`linear`), tránh dùng mean toàn cục.
9. **Rolling mean kiểm tra gì?** Kiểm tra sự trôi dạt kỳ vọng cục bộ để đánh giá tính dừng (stationarity).
10. **ACF nhận biết mùa vụ thế nào?** Xuất hiện các đỉnh nhô cao lặp lại đều đặn tại các lag bội số chu kỳ $s$ (lag 12, 24, 36).
11. **Residual giống White Noise nghĩa là gì?** Phép phân rã đã trích xuất sạch Trend và Seasonality, không bỏ sót quy luật ẩn.
12. **Vai trò trực quan hóa:** Phát hiện nhanh xu hướng, mùa vụ, đổi phương sai, NaN và outlier trước khi chọn mô hình.
