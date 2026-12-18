# Description — Lab 4: Dự báo Chuỗi Thời Gian Đa Biến (Electricity Load + Weather)

## 1. Đề bài / Yêu cầu Gốc

### 1. Mục tiêu
- Hiểu cách mô hình hóa chuỗi thời gian đa biến (Multivariate Time Series).
- Triển khai và so sánh ba nhóm mô hình trên dữ liệu điện năng và thời tiết (`load`, `temperature`, `humidity`, `wind_speed`):
  - **VAR** (mô hình thống kê Baseline)
  - **XGBoost** (Machine Learning)
  - **LSTM** (Deep Learning)
- Đánh giá mô hình bằng **RMSE**, **MAE**, **MAPE**.

### 2. Dataset và Bài toán
- **Dataset:** Electricity Load Diagrams Dataset (UCI) kết hợp thời tiết gồm 4 biến: `load`, `temperature`, `humidity`, `wind_speed`.
- **Vector tại thời điểm $t$:** $X_t = [\text{load}_t, \text{temp}_t, \text{humidity}_t, \text{wind}_t]$.
- **Mục tiêu dự báo:** Sử dụng lịch sử 24 giờ gần nhất ($L = 24$) để dự đoán điện năng tiêu thụ ở bước tiếp theo $\text{load}_{t+1}$.

### 3. Data Understanding
- Kiểm tra Missing values, Outliers, Seasonality (chu kỳ ngày, chu kỳ tuần).
- Trực quan hóa: biểu đồ `load` theo thời gian, `load` vs `temperature`, ma trận tương quan (correlation matrix).

### 4. Preprocessing
- Chuẩn hóa tất cả biến bằng `StandardScaler` (fit chỉ trên Train để tránh data leakage).
- Chia dữ liệu theo thứ tự thời gian (không shuffle): **Train 70%**, **Validation 15%**, **Test 15%**.

### 5. Feature Engineering cho ML và DL
- **Lag Window $L = 24$:** Lấy 24 bước gần nhất của cả 4 biến.
- **Rolling Features (chỉ dùng cho XGBoost):** Rolling mean 6 giờ, Rolling std 24 giờ, Load trend ($\text{load}_{t} - \text{load}_{t-1}$).

### 6. Ba Mô hình So sánh
- **Mô hình 1 — VAR (Statistical Baseline):** Kiểm tra ADF (sai phân nếu không dừng), chọn bậc trễ theo AIC/BIC, huấn luyện VAR trên vector 4 biến, đánh giá trên cột `load`.
- **Mô hình 2 — XGBoost (ML):** Đầu vào vector phẳng từ cửa sổ lag 24h + rolling features; tinh chỉnh `max_depth`, `n_estimators` với early stopping trên validation set.
- **Mô hình 3 — LSTM (DL):** Tensor 3D `(batch_samples, 24, 4)`; kiến trúc `LSTM(64) -> LSTM(32) -> Dense(1)`, Loss `MSE`, Optimizer `Adam`.

### 7. Backtesting, Đánh giá & Phân tích
- Áp dụng **Walk-forward Validation** cho cả 3 mô hình: Train -> predict $t+1$ -> thêm vào chuỗi -> predict $t+2$ -> ...
- Đánh giá và so sánh RMSE, MAE, MAPE giữa VAR, XGBoost, LSTM.
- Trả lời 6 câu hỏi phân tích.

### 8. Bài tập Nâng cao — Traffic Forecasting
- Sử dụng dataset **METR-LA** hoặc **PEMS-BAY** (California Highway Sensors, tốc độ xe tại 207 trạm mỗi 5 phút).
- Dự báo đa bước 15, 30, 60 phút phía trước (tham khảo chuẩn benchmark DCRNN).

---

## 2. Yêu cầu Mở rộng đã Thống nhất

- **Phạm vi:** Triển khai đầy đủ luồng Multivariate EDA, `StandardScaler` fit-on-train, chronological split `70/15/15`, 3 mô hình `VAR`, `XGBoost`, `LSTM`, Walk-forward Validation và 1-Batch Sanity Overfit test cho LSTM. Phần Traffic Forecasting (`METR-LA`/`PEMS-BAY`) được thiết kế ở mức module mở rộng nâng cao.
- **Chống rò rỉ:** `StandardScaler` fit duy nhất trên tập Train (70%); Val/Test chỉ gọi `transform`, sau đó `inverse_transform` khi tính metric trên thang đo gốc (hoặc ghi rõ thang đo).

---

## 3. Tiêu chí Nghiệm thu (Acceptance Criteria)

- Chia chronological `70/15/15`, không shuffle, `StandardScaler` fit-on-train.
- LSTM vượt qua **1-Batch Sanity Overfit Gate** trước khi train toàn tập.
- Bảng so sánh RMSE, MAE, MAPE của cả 3 mô hình (VAR, XGBoost, LSTM) kèm Walk-forward Validation và trả lời 6 câu hỏi phân tích trong `walkthrough.md`.
