# Description — Lab 3: Dự báo Chuỗi Thời Gian Đơn Biến bằng Machine Learning (XGBoost)

## 1. Đề bài / Yêu cầu Gốc

### Mục tiêu
- Chuyển bài toán chuỗi thời gian -> học có giám sát (Supervised Learning).
- Huấn luyện mô hình XGBoost Regressor.
- Đánh giá chất lượng dự báo.

### Bài tập Thực hành
Cho một chuỗi thời gian đơn biến $y$, dự đoán giá trị tại thời điểm tiếp theo dựa trên các giá trị trong quá khứ theo 7 bước:
1. **Bước 1:** Chuẩn bị dữ liệu.
2. **Bước 2:** Tạo lag features (Supervised Learning).
3. **Bước 3:** Chia `X - y`.
4. **Bước 4:** Chia train / test theo thời gian.
5. **Bước 5:** Huấn luyện mô hình XGBoost.
6. **Bước 6:** Dự đoán và đánh giá.
7. **Bước 7:** Phân tích feature importance để tìm hiểu lag nào ảnh hưởng mạnh nhất đến dự báo.

### Bài tập Nâng cao
1. Thêm `rolling mean` / `rolling std`.
2. Dự báo multi-step.
3. Tune hyperparameter bằng `TimeSeriesSplit`.
4. So sánh với Random Forest (và Linear Regression).

### Câu hỏi cần trả lời
1. So sánh XGBoost với Linear Regression.
2. Điều gì xảy ra khi tăng số lag $p$?
3. Khi nào XGBoost phù hợp hơn ARIMA?

### Dataset
- **Hourly Energy Consumption:** Dữ liệu tiêu thụ năng lượng hàng giờ trong hơn 10 năm từ PJM (Megawatt).
- **File / Link:** `AEP_hourly.csv` — `https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption?select=AEP_hourly.csv`

---

## 2. Yêu cầu Mở rộng đã Thống nhất

- **Phạm vi:** Chuyển đổi chuỗi `AEP_hourly.csv` thành bài toán hồi quy có giám sát với lag features & rolling features nhân quả, huấn luyện & so sánh XGBoost, Random Forest, Linear Regression, `TimeSeriesSplit` CV và dự báo multi-step.
- **Chống rò rỉ:** Mọi lag và rolling feature phải tính nhân quả (dùng `shift(1)` trước rolling để không lọt giá trị hiện tại `t` vào input dự báo `t`), chia train/test theo thời gian.

---

## 3. Tiêu chí Nghiệm thu (Acceptance Criteria)

- Feature engineering không rò rỉ dữ liệu tương lai (`shift(k)` với $k \ge 1$).
- Đánh giá đầy đủ trên tập test bằng MAE, RMSE, MAPE; có bảng so sánh XGBoost vs Random Forest vs Linear Regression.
- Có biểu đồ Feature Importance và câu trả lời cho 3 câu hỏi phân tích trong `walkthrough.md`.
