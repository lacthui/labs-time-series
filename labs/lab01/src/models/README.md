# Phân hệ Phân tích Thống kê L2 (`src/models/`)

## 1. Thông tin chung
- **Vị trí thư mục:** `labs/lab01/src/models/`
- **Tầng kiến trúc:** `L2 Analytics` (phụ thuộc `src/utils/` và `pandas`/`numpy`/`statsmodels`).

## 2. Mục đích & Hợp đồng Giao tiếp
- **Module thực tế:**
  - `autocorr.py`: `compute_acf_pacf(series, nlags=40, alpha=0.05) -> AutocorrResult` — tính ACF, PACF, dải phẳng 95% ($\pm 1.96/\sqrt{N}$) và các lag vượt ngưỡng (loại lag 0).
  - `decomposition.py`: `decompose_series(series, method="stl"|"classical", model="additive"|"multiplicative", period=12) -> DecomposeResult` — tách `observed, trend, seasonal, residual` kèm thống kê phần dư.
  - `outliers.py`: `compute_rolling_stats(series, window=12)`, `detect_outliers_zscore(series, threshold=3.0)`, `detect_outliers_iqr(series, multiplier=1.5)`.

## 3. Thảo luận Kỹ thuật & Điều kiện Biên
- **Lưu ý về `STL`:** `statsmodels.tsa.seasonal.STL` mặc định là mô hình **cộng tính** ($Y_t = T_t + S_t + R_t$); với `AirPassengers` có biên độ phình theo Trend, có thể biến đổi `np.log(y)` trước khi chạy `STL` (`Log-STL`) để ổn định phương sai phần dư.
- **Phát hiện Outlier bằng IQR trước khi điền Missing:** `detect_outliers_iqr` tự bỏ `NaN` (`.dropna()`) nên chạy trực tiếp được trên chuỗi lỗi mà không bị `ffill`/`interpolate` lan truyền giá trị ngoại lai.
