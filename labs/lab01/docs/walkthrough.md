# Walkthrough — Lab 1: Khám phá, ACF/PACF, White Noise, Decomposition & Chất lượng Dữ liệu

---

## Section 1 — Spec & Baseline Setup (Mục 1.0)

### 1.0. Tóm tắt Hiểu đề & Hợp đồng Thực thi
- **Bài toán:** Thực hành 6 bài tập phân tích cấu trúc chuỗi thời gian và kiểm định chất lượng dữ liệu trước khi mô hình hóa dự báo (ACF/PACF 40 lags, White Noise 1000 điểm, STL/Classical Decomposition, Phát hiện Outlier bằng IQR trước & Xử lý Missing bằng `ffill`/`interpolate`, Trực quan hóa mùa vụ và Báo cáo 7 mục + 12 câu hỏi lý thuyết).
- **Dữ liệu & Tham số chuẩn (`config/default_config.yaml`):**
  - `AirPassengers`: 144 quan sát theo tháng (`1949-01-01` đến `1960-12-01`, `freq="MS"` -> `1 lag = 1 tháng`), `DatetimeIndex` tăng dần, `float64`, `144/144 non-null`.
  - `Synthetic White Noise`: `N = 1000`, phân phối chuẩn tắc $\mathcal{N}(0, 1)$, `seed = 42`.
  - Tham số: `max_lags = 40`, `rolling_window = 12`, `seasonal_period = 12`, `confidence_alpha = 0.05`, `iqr_multiplier = 1.5`, `zscore_threshold = 3.0`, `missing_inject_count = 8`, `outlier_inject_count = 3`.
- **Mốc Baseline & Ngưỡng chấp nhận:**
  - White Noise (`N=1000`): Tỷ lệ lag 1..40 vượt ngưỡng 95% ($\pm 1.96/\sqrt{1000} \approx \pm 0.062$) xấp xỉ $\le 5\%$.
  - AirPassengers (`N=144`): Vượt dải phẳng 95% ($\pm 1.96/\sqrt{144} \approx \pm 0.163$) ở phần lớn các lag, đặc biệt lag 1 và lag 12.
  - Data Quality (Bài 4): Phát hiện `3/3` outlier giả lập bằng IQR (`1.5x`) trước khi điền khuyết; sau `ffill` và `interpolate` đạt `isna().sum() == 0`.

---

## Section 2 — Methods, Experiment Changelog & Artifacts Map

### 2.1. Run Thực nghiệm Chuẩn (`run_20261217T010539Z`)
- **Lệnh chạy tái lập:** `python -m src.evaluation.pipeline` (tại `labs/lab01/`)
- **Artifacts đã xuất bản (`outputs/published/lab01/`):**
  - Số liệu tổng hợp: `outputs/published/lab01/metrics/summary.json`
  - Cấu hình & tái lập: `outputs/published/lab01/config.yaml`, `outputs/published/lab01/environment_snapshot.json`, `outputs/published/lab01/provenance.json`
  - Manifest kiểm chứng SHA-256: `outputs/published/manifest.json`
  - Notebook Dual-Mode (đã execute có output): `notebooks/lab01_eda.ipynb`
  - Báo cáo HTML trực quan (full-width Tiếng Việt): `report/index.html`

### 2.2. Phân tích Chi tiết Từng Bài Tập & Đường dẫn Artifact Tương ứng

#### Bài tập 1 — Tải dữ liệu (`head`, `info`, `plot`) & Phân tích ACF/PACF (40 lags)
- **Artifacts:**
  - `outputs/published/lab01/metrics/summary.json` (`dataset.head`, `dataset.index_type`, `autocorrelation`)
  - `outputs/published/lab01/plots/01_airpassengers_overview.png`
  - `outputs/published/lab01/plots/02_acf_pacf_airpassengers.png`
- **Phân tích:**
  - Chuỗi gồm `144` quan sát từ `1949-01-01` đến `1960-12-01` (`Min = 104`, `Max = 622`, `Mean = 280.30`, `Std = 119.97`, `0` NaN).
  - Vì mỗi dòng cách nhau **1 tháng**, `1 lag = 1 tháng` (nên lag 12 là **12 tháng / 1 năm**).
  - **Trả lời 3 câu hỏi Bài 1:**
    1. *Chuỗi có tự tương quan mạnh không?* **Có, rất mạnh.** Toàn bộ `40/40` lags ACF vượt dải phẳng 95% (`+/-0.163`), riêng lag 1 đạt `ACF = 0.948`.
    2. *Có xu hướng/mùa vụ thể hiện qua ACF/PACF không?* **Có cả hai.** ACF suy giảm chậm qua 40 lags -> Trend tăng; các đỉnh lặp tại lag `12, 24, 36` trên ACF và gai mạnh tại lag `12–13` trên PACF -> Mùa vụ chu kỳ 12 tháng.
    3. *Lag nào quan trọng nhất?* **Lag 1** (`ACF = 0.948`, PACF lớn nhất) và **Lag 12** (`ACF = 0.760`).

#### Bài tập 2 — Kiểm tra White Noise (1000 điểm) & So sánh với AirPassengers
- **Artifacts:**
  - `outputs/published/lab01/plots/03a_white_noise_series.png`
  - `outputs/published/lab01/plots/03_white_noise_vs_airpassengers_acf.png` (dùng `bartlett_confint=False` để vẽ dải phẳng 95% kiểm định White Noise)
- **Phân tích & 5 dòng mô tả sự khác nhau:**
  1. White Noise (`N = 1000`, `mean = -0.0289`, `std = 0.9892`) có các giá trị độc lập ngẫu nhiên nên hệ số tự tương quan gần 0 ở mọi độ trễ.
  2. Chỉ có `1/40` lag (`2.5%`, tại lag 1) vượt nhẹ ngưỡng tin cậy 95% (`+/-0.062`), đúng kỳ vọng ngẫu nhiên `<= 5%`.
  3. Ngược lại, `AirPassengers` có `40/40` lags vượt dải phẳng 95% (`+/-0.163`) với độ trễ giảm rất chậm.
  4. White Noise không có đỉnh chu kỳ lặp lại, trong khi `AirPassengers` lộ rõ các đỉnh tuần hoàn tại bội số 12 (`12, 24, 36`).
  5. Do đó White Noise không thể dự báo từ quá khứ, còn `AirPassengers` giàu cấu trúc quy luật để mô hình hóa.

#### Bài tập 3 — Phân rã chuỗi thời gian theo tháng (STL & Classical Multiplicative)
- **Artifacts:**
  - `outputs/published/lab01/plots/04_decomposition_stl.png`
  - `outputs/published/lab01/plots/04b_decomposition_classical.png`
  - `outputs/published/lab01/plots/04c_residual_acf_comparison.png`
- **Phân tích & Trả lời 3 câu hỏi Bài 3:**
  - *Chuỗi đã chọn:* Chuỗi **theo tháng** `AirPassengers` (`period = 12`).
  - *Xu hướng tăng/giảm?* **Tăng mạnh và liên tục** từ `122.55` (1949) lên `500.71` (1960).
  - *Mùa vụ mạnh hay yếu?* **Rất mạnh**, chu kỳ 12 tháng lặp lại ổn định qua mọi năm (`biên độ = 250.86` ở STL) và biên độ phình to theo Trend.
  - *Residual có giống White Noise không?* Với **STL**, phần dư dao động quanh `0` (`mean = 0.2741`, `std = 6.9164`), `16.7%` lags ACF vượt dải phẳng 95% — tách sạch hơn **Classical Multiplicative** (`62.5%` lags vẫn còn sóng tự tương quan). *(Lưu ý: `STL` trong `statsmodels` mặc định là cộng tính; với `AirPassengers` có phương sai phình theo Trend, nếu muốn tách nhân tính chuẩn nên áp dụng `STL(np.log(y))` trước khi đánh giá phần dư).*

#### Bài tập 4 — Kiểm tra & Xử lý Chất lượng Dữ liệu (IQR-First -> Missing Imputation)
- **Artifacts:**
  - `outputs/published/lab01/plots/05a_missing_injected_check.png` (4.1 & 4.2: Tạo 8 NaN & kiểm tra `isna().sum()`)
  - `outputs/published/lab01/plots/05c_outlier_detection_methods.png` (4.3: Phát hiện Outlier bằng **IQR 1.5x trước** khi xử lý missing)
  - `outputs/published/lab01/plots/05b_missing_imputation_compare.png` (4.4: Loại outlier về NaN rồi xử lý Missing bằng `Forward-Fill` và `Interpolation`)
  - `outputs/published/lab01/plots/05_data_quality_missing_outliers.png` (4.5: Tổng hợp Trước [8 NaN + 3 gai >850] và Sau khi xử lý sạch [0 NaN, 0 gai])
- **Phân tích:**
  - Chuỗi gốc sạch (`0` NaN, `0` outlier vì `Max = 622 < 631.25`). Sau khi chèn 3 outlier `> 850`, ngưỡng trên IQR của chuỗi đã chèn lỗi là `633.9`.
  - Khi chèn có kiểm soát `8` điểm `NaN` (tránh index 0) và `3` điểm outlier (`1955-05-01`, `1957-03-01`, `1960-08-01`):
    1. Kiểm tra `isna().sum() = 8`.
    2. **Phát hiện outlier bằng IQR trước:** `detect_outliers_iqr(corrupted, multiplier=1.5)` bắt chính xác **`3/3`** outlier ngay trên chuỗi chưa điền NaN *(chọn `IQR` theo lựa chọn `Z-score hoặc IQR` của đề bài vì ít nhạy với ngoại lai lớn)*.
    3. **Loại outlier & Xử lý missing sau:** Gán 3 điểm outlier về `NaN`, rồi dùng `ffill` (bậc thang ngang) và `time interpolate` (nội suy tuyến tính mượt) -> chuỗi sau xử lý sạch hoàn toàn (`0` NaN và không còn 3 gai `> 850`).

#### Bài tập 5 — Trực quan hóa Xu hướng, Biến động & Mùa vụ
- **Artifacts:**
  - `outputs/published/lab01/plots/06_rolling_mean_std.png`
  - `outputs/published/lab01/plots/07_seasonal_monthly_plot.png`
  - `outputs/published/lab01/plots/08_seasonality_heatmap.png`
- **Phân tích:**
  - Rolling Mean và Rolling Std (`window = 12`) cùng tăng dần theo thời gian -> khẳng định chuỗi **không dừng** cả về kỳ vọng lẫn phương sai.
  - Seasonal Plot và Heatmap `Tháng x Năm` cho thấy **đỉnh mùa vụ rơi vào tháng 7–8** (cao nhất `622` vào tháng 7/1960), **đáy rơi vào tháng 11**.

#### Phụ lục Mở rộng (Bài 1 bổ sung)
- **Artifacts:**
  - `outputs/published/lab01/plots/00_dataset_distribution_summary.png` (Histogram + KDE trục Y số nguyên & Boxplot: phân phối lệch phải `Mean = 280.3 > Median = 265.5`)
  - `outputs/published/lab01/plots/02b_lag_scatter_plot.png` (Lag Plot: `y(t)` vs `y(t-1)` đạt `r = 0.960`, `y(t-12)` đạt `r = 0.991`)

---

## Section 3 — Results, Diagnostics & Final Technical Report (Bài tập 6 & 12 Q&A)

### 3.1. Bảng Tổng hợp Báo cáo 7 Mục (Bài tập 6)

| Hạng mục (Bài tập 6) | Kết luận Thực đo |
|---|---|
| 1. Mô tả dataset | `AirPassengers`: 144 quan sát theo tháng (`1949-01-01` -> `1960-12-01`), min `104`, max `622`, mean `280.30`, std `119.97`. |
| 2. Kiểm tra ACF/PACF | Tự tương quan rất mạnh (`40/40` lags ACF vượt 95%), mạnh nhất tại lag `1` (`0.948`) và lag mùa vụ `12` (`0.760`). |
| 3. Kiểm tra White Noise | White Noise 1000 điểm chỉ có `1/40` (`2.5%`) lag vượt 95%, trái ngược hoàn toàn với cấu trúc có nhớ dài của AirPassengers. |
| 4. Phân rã chuỗi | Xu hướng tăng mạnh dài hạn (`122.55 -> 500.71`), mùa vụ chu kỳ 12 tháng rất mạnh (`250.86`); phần dư STL sạch hơn Classical (`16.7%` vs `62.5%`). |
| 5. Chất lượng dữ liệu | Chuỗi gốc sạch (`0` NaN, `0` outlier). Khi giả lập `8` NaN và `3` outliers: **IQR phát hiện `3/3` outliers trước**, sau đó `ffill`/`interpolate` khôi phục `0` NaN. |
| 6. Ý nghĩa trực quan hóa | Rolling stats chứng minh chuỗi không dừng; Heatmap & Seasonal plot xác định rõ đỉnh du lịch hè (tháng 7–8). |
| 7. Kết luận dự báo | **RẤT PHÙ HỢP ĐỂ DỰ BÁO:** Chuỗi chứa tín hiệu Trend + Seasonality rõ ràng, không phải White Noise. Khi sang Lab 2, cần áp dụng log-transform/sai phân thường (`d=1`) + sai phân mùa vụ (`D=1, s=12`) và mô hình SARIMA. |

### 3.2. Giải đáp 12 Câu hỏi Lý thuyết & Phân tích Lab 1
1. **Tự tương quan (Autocorrelation):** Đo tương quan tuyến tính giữa $y_t$ và $y_{t-k}$, giúp nhận diện tính có nhớ, xu hướng và mùa vụ.
2. **ACF vs PACF & Lag quan trọng:** ACF đo cả tương quan gián tiếp, PACF đo tương quan trực tiếp sau khi khử lag trung gian; lag quan trọng là lag vượt dải tin cậy 95% (lag 1 `0.948`, lag 12 `0.760`).
3. **White Noise & Cách nhận biết:** Chuỗi ngẫu nhiên $\mu=0$, $\sigma^2$ hằng, độc lập; nhận biết khi $\ge 95\%$ lag ACF nằm trong dải phẳng 95% (White Noise `N=1000` chỉ vượt `1/40 = 2.5%`).
4. **White Noise có dự báo được không?** Không, vì quá khứ độc lập hoàn toàn với tương lai (`ACF ~ 0`).
5. **Thành phần phân rã:** `Observed`, `Trend` (xu hướng dài hạn), `Seasonal` (chu kỳ lặp 12 tháng), `Residual` (nhiễu còn lại).
6. **Cộng vs Nhân:** Cộng giả định biên độ mùa vụ không đổi; Nhân có biên độ mùa vụ tăng theo Trend (phù hợp với `AirPassengers`).
7. **3 lỗi chất lượng phổ biến:** Missing values (`NaN`), Outliers (gai bất thường), và sai/thiếu/trùng mốc `DatetimeIndex`.
8. **Xử lý Missing:** `ffill`, `bfill` (cục bộ đầu chuỗi) và `interpolate` (`time`/`linear`), tránh dùng mean toàn cục.
9. **Rolling mean kiểm tra gì?** Kiểm tra sự trôi dạt kỳ vọng cục bộ để đánh giá tính dừng (stationarity).
10. **ACF nhận biết mùa vụ thế nào?** Xuất hiện các đỉnh nhô cao lặp lại đều đặn tại các lag bội số chu kỳ $s$ (lag 12, 24, 36).
11. **Residual giống White Noise nghĩa là gì?** Phép phân rã đã trích xuất sạch Trend và Seasonality, không bỏ sót quy luật ẩn.
12. **Vai trò trực quan hóa:** Phát hiện nhanh xu hướng, mùa vụ, đổi phương sai, NaN và outlier trước khi chọn mô hình.
