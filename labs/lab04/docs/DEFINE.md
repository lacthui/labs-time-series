# 1. PROJECT NAME

- **Official Project Name / Short Name:** lab04
- **Tên mô tả:** Lab 4 — Dự báo Chuỗi Thời Gian Đa Biến (Electricity Load + Weather: VAR, XGBoost, LSTM & Walk-forward)
- **Domain:** Multivariate Time-Series & Deep Learning Forecasting
- **Project Type:** Multivariate Multi-Model Forecasting & Backtesting
- **Mô tả ngắn:** Xây dựng và đối chứng 3 nhóm mô hình (VAR thống kê, XGBoost ML, LSTM Deep Learning) trên dữ liệu đa biến điện năng + thời tiết với cửa sổ trượt 24 giờ và Walk-forward Validation, kèm mở rộng Traffic Forecasting (`METR-LA`/`PEMS-BAY`).

---

# 2. PROBLEM

## 2.1. Current Situation (Hiện trạng)
Nhu cầu tiêu thụ điện năng (`load`) phụ thuộc mạnh vào các yếu tố ngoại sinh như nhiệt độ, độ ẩm, tốc độ gió và chu kỳ ngày/tuần. Mô hình đơn biến bỏ qua thông tin thời tiết, trong khi mô hình đa biến đòi hỏi đồng bộ hóa cửa sổ trễ, chuẩn hóa không rò rỉ và đánh giá Walk-forward sát thực tế.

## 2.2. Pain Points (Điểm đau)
| Nhóm | Vấn đề |
|---|---|
| Dữ liệu đa biến | Khác biệt đơn vị đo giữa `load`, `temperature`, `humidity`, `wind_speed` dễ gây lệch gradient hoặc bias |
| Đánh giá mô hình | Dự báo tĩnh một lần không phản ánh khả năng cuốn chiếu thực tế (cần Walk-forward Validation) |
| Deep Learning | LSTM dễ overfit hoặc sai lệch shape tensor `(batch, 24, 4)` nếu không có Sanity Overfit test |

---

# 3. TARGET USER

| Attribute | Description | Requirement |
|---|---|---|
| User Group | Sinh viên / Kỹ sư AI thực hành Lab 4 | Pipeline đa biến thống nhất công bằng giữa VAR, XGBoost và LSTM |
| Goals | So sánh công bằng 3 họ mô hình trên cùng split `70/15/15` và Walk-forward | Đầy đủ RMSE, MAE, MAPE và phân tích 6 câu hỏi |
| Interface | Python modules (`src/`) + Notebook + `walkthrough.md` | 0 emoji, tái lập được |

---

# 4. INPUT / OUTPUT

## 4.1. Input Specification
- **Dataset chính:** Electricity Load + Weather (`load`, `temperature`, `humidity`, `wind_speed`), tần suất theo giờ.
- **Dataset nâng cao:** `METR-LA` hoặc `PEMS-BAY` (207 cảm biến, 5 phút/bước, dự báo 15/30/60 phút).
- **Cấu hình mặc định (`config/default_config.yaml`):**

| Tham số | Kiểu / Đơn vị | Giá trị Confirmed |
|---|---|---|
| `target_col` | `str` | `load` |
| `feature_cols` | `list[str]` | `["load", "temperature", "humidity", "wind_speed"]` |
| `lookback` | `int` (hours) | `24` |
| `horizon` | `int` (step) | `1` |
| `train_ratio` | `float` | `0.70` |
| `val_ratio` | `float` | `0.15` |
| `test_ratio` | `float` | `0.15` |
| `split_strategy` | `str` | `chronological` |
| `seed` | `int` | `42` |

## 4.2. Output Specification
- Bảng so sánh RMSE, MAE, MAPE trên tập Test và Walk-forward Validation cho VAR, XGBoost, LSTM.
- Biểu đồ EDA (load theo thời gian, load vs temperature, correlation matrix), Learning curves của LSTM, và biểu đồ dự báo đối chiếu.

---

# 5. CORE FEATURES & MODELS (Scope Boundary)

1. **Multivariate Preprocessor:** Chronological split `70/15/15`, `StandardScaler` fit-on-train, tạo cửa sổ trượt `L=24`.
2. **Model 1 — VAR (Statistical Baseline):** ADF test, sai phân nếu cần, chọn lag theo AIC/BIC, dự báo vector 4 biến và trích cột `load`.
3. **Model 2 — XGBoost (ML):** Vector phẳng 24h của 4 biến + Rolling mean 6h, Rolling std 24h, Load trend; early stopping trên Validation.
4. **Model 3 — LSTM (DL):** Tensor `(batch, 24, 4)` -> `LSTM(64) -> LSTM(32) -> Dense(1)`, Loss `MSE`, Optimizer `Adam`, bắt buộc 1-batch sanity overfit gate.
5. **Walk-forward Backtester:** Dự báo cuốn chiếu `t+1, t+2, ...` cho cả 3 mô hình.
6. **Advanced Module (Optional/Extension):** Khung chuẩn bị dữ liệu & dự báo đa bước (15/30/60 phút) cho `METR-LA` / `PEMS-BAY`.

---

# 6. EVALUATION CRITERIA

- **Chỉ số đo lường:** RMSE, MAE, MAPE trên cột `load` (thang đo gốc sau `inverse_transform`).
- **Gates bắt buộc:**
  - Anti-leakage: `StandardScaler` fit chỉ trên Train 70%.
  - DL Sanity Gate: 1-batch overfit giảm MSE loss về sát 0.
- **Kiểm thử tự động:** `pytest tests/ -q` pass 100%.
