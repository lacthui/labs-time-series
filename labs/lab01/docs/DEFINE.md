# 1. PROJECT NAME

- **Official Project Name / Short Name:** lab01
- **Tên mô tả:** Lab 1 — Khám phá Chuỗi Thời Gian, ACF/PACF, White Noise, Decomposition & Chất lượng Dữ liệu
- **Domain:** Time-Series Exploratory Data Analysis (EDA) & Data Quality
- **Project Type:** Statistical Analysis, Decomposition & Visualization
- **Mô tả ngắn:** Thực hành 6 bài tập phân tích cấu trúc chuỗi thời gian (tự tương quan ACF/PACF, kiểm tra White Noise, phân rã STL/Classical, xử lý missing/outliers, trực quan hóa mùa vụ) để đánh giá mức độ phù hợp cho bài toán dự báo.

---

# 2. PROBLEM

## 2.1. Current Situation (Hiện trạng)
Dữ liệu chuỗi thời gian thô thường chứa xu hướng, tính mùa vụ, nhiễu ngẫu nhiên, giá trị thiếu (NaN) và điểm bất thường (outliers). Nếu đưa thẳng vào mô hình dự báo mà không phân tích cấu trúc và làm sạch, mô hình dễ học nhiễu hoặc cho kết quả sai lệch.

## 2.2. Pain Points (Điểm đau)
| Nhóm | Vấn đề |
|---|---|
| Kỹ sư / Nhà nghiên cứu | Khó phân biệt chuỗi có quy luật dự báo được hay chỉ là White Noise ngẫu nhiên |
| Dữ liệu | Có thể chứa giá trị thiếu, ngoại lai hoặc phương sai thay đổi theo thời gian |

## 2.3. Impact (Tác động)
Cung cấp quy trình chuẩn để chẩn đoán cấu trúc chuỗi thời gian và làm sạch dữ liệu trước khi bước sang giai đoạn mô hình hóa (Lab 2–4).

---

# 3. TARGET USER

| Attribute | Description | Requirement |
|---|---|---|
| User Group | Sinh viên / Kỹ sư Data Science thực hành Lab 1 | Cần quy trình rõ ràng, tái lập được |
| Goals | Trả lời đầy đủ 6 bài tập phân tích & đánh giá khả năng dự báo | Đầy đủ biểu đồ, thống kê định lượng và kết luận |
| Interface | Python modules (`src/`) + Notebook Dual-Mode + `walkthrough.md` | 0 emoji, hình ảnh lưu trữ và đọc kiểm chứng được |

---

# 4. INPUT / OUTPUT

## 4.1. Input Specification
- **Nguồn dữ liệu:**
  - Chuỗi AirPassengers (theo tháng, 1949–1960, 144 quan sát).
  - Chuỗi White Noise tổng hợp bằng NumPy (`N = 1000`, phân phối chuẩn tắc, `seed = 42`).
  - Chuỗi giả lập có missing values (NaN) và outliers để kiểm thử chất lượng dữ liệu.
- **Cấu hình mặc định (`config/default_config.yaml`):**

| Tham số | Kiểu / Đơn vị | Giá trị Confirmed |
|---|---|---|
| `seed` | `int` | `42` |
| `max_lags` | `int` (lags) | `40` |
| `rolling_window` | `int` (months) | `12` |
| `seasonal_period` | `int` (months) | `12` |
| `white_noise_n` | `int` (points) | `1000` |

## 4.2. Output Specification
- **Outputs / Artifacts:** `outputs/runs/<run_id>/` chứa các biểu đồ (ACF/PACF, White Noise vs AirPassengers, Decomposition 4 thành phần, trước/sau xử lý missing & outliers, rolling stats, seasonal plot, heatmap `month x year`) và JSON thống kê.
- **Báo cáo:** Mục 6 được tổng hợp hoàn chỉnh trong `walkthrough.md`.

---

# 5. CORE FEATURES & MODELS (Scope Boundary)

1. **ACF/PACF Analyzer:** Tính và vẽ ACF/PACF đến 40 lags kèm dải tin cậy 95%.
2. **White Noise Checker:** Sinh 1000 điểm White Noise, kiểm tra tỷ lệ lag vượt ngưỡng 95% và đối chiếu với AirPassengers.
3. **Time-Series Decomposer:** Phân rã chuỗi bằng STL hoặc Classical Decomposition (Observed, Trend, Seasonal, Residual).
4. **Data Quality Handler:** Giả lập & kiểm tra `isna().sum()`, xử lý bằng `ffill` & `interpolate`, phát hiện outlier bằng Rolling mean/std, Z-score/IQR.
5. **Seasonality Visualizer:** Line chart, Rolling mean/std (`window=12`), Seasonal plot theo tháng, Heatmap `month x year`.

*(Ngoài phạm vi: Huấn luyện mô hình ARIMA/SARIMA, XGBoost, LSTM.)*

---

# 6. EVALUATION CRITERIA

- **Chỉ số kiểm chứng:** Tỷ lệ lag vượt ngưỡng 95% với White Noise (~5% hoặc ít hơn), `isna().sum() == 0` sau xử lý, số lượng outlier phát hiện theo ngưỡng Z-score/IQR.
- **Kiểm thử tự động:** `pytest tests/ -q` pass 100%, không chứa emoji.
