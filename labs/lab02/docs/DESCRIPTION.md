# Description — Lab 2: Kiểm định ADF & Mô hình ARIMA / SARIMA

## 1. Đề bài / Yêu cầu Gốc

### Mục tiêu
1. Nhận diện chuỗi dừng / không dừng.
2. Thực hiện và diễn giải kiểm định ADF.
3. Xác định tham số `d` trong ARIMA.
4. Kết hợp ADF với ACF/PACF.
5. Chuẩn bị dữ liệu đúng cách cho ARIMA / SARIMA.
6. Đánh giá mô hình.

### Bài tập Thực hành (Dataset 1: Monthly Retail Sales `a10.csv`)
- **Bài 1 (EDA):** Load dữ liệu, chuyển `date` thành index thời gian, vẽ đồ thị chuỗi thời gian. Trả lời: chuỗi có xu hướng không, có dấu hiệu mùa vụ không, có khả năng dừng không?
- **Bài 2 (ADF trên chuỗi gốc):** Thực hiện ADF cho chuỗi gốc (ADF statistic, p-value, kết luận). Trả lời: $H_0$ của ADF là gì, p-value cho biết điều gì, chuỗi có dừng không?
- **Bài 3 (Sai phân & kiểm định lại):** Sai phân bậc 1, vẽ lại đồ thị sau sai phân, kiểm định ADF lần 2. Trả lời: sau sai phân chuỗi đã dừng chưa, giá trị `d` trong ARIMA là bao nhiêu?
- **Bài 4 (ACF & PACF):** Vẽ ACF và PACF của chuỗi đã dừng, đề xuất `(p, d, q)`. Trả lời: ACF cắt cụt ở lag nào, PACF cắt cụt ở lag nào, gợi ý mô hình `ARIMA(p, d, q)`?
- **Bài 5 (Thiết lập ARIMA, Dự đoán, Đánh giá):**
  1. Chia dữ liệu `train (80%)`, `test (20%)` giữ nguyên thứ tự thời gian (không shuffle).
  2. Đề xuất 1–2 mô hình ARIMA (ví dụ `ARIMA(1,1,1)`, `ARIMA(2,1,1)`), fit trên train, ghi lại AIC và BIC.
  3. Chẩn đoán phần dư (Residual Diagnostics): vẽ Residuals theo thời gian, ACF của residuals; kiểm tra mean xấp xỉ 0 và tự tương quan.
  4. Dự đoán trên tập test, vẽ đồ thị Train, Test (thực tế), Forecast.
  5. Đánh giá bằng MAE, RMSE, MAPE và trả lời 9 câu hỏi phân tích.

### Bài tập Nâng cao (Dataset 2: AirPassengers `airline-passengers.csv`)
1. Vẽ chuỗi thời gian -> nhận diện mùa vụ (`s = 12`).
2. ADF chuỗi gốc -> không dừng.
3. Sai phân thường (`d = 1`) + mùa vụ (`D = 1`).
4. ACF/PACF -> xác định `(p, q, P, Q)`.
5. Fit SARIMA.
6. Forecast & đánh giá (MAE, RMSE).
7. So sánh với ARIMA.

### Dataset
- **Dataset 1:** Monthly Retail Sales (`a10.csv`) — `https://raw.githubusercontent.com/selva86/datasets/master/a10.csv`
- **Dataset 2:** AirPassengers (`airline-passengers.csv`) — `https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv`

---

## 2. Yêu cầu Mở rộng đã Thống nhất

- **Phạm vi:** Kiểm định tính dừng ADF, sai phân `(d, D)`, nhận diện `(p, q, P, Q)`, fit ARIMA/SARIMA, chẩn đoán phần dư và đánh giá trên tập Test (chronological 80/20).
- **Tech stack:** `pandas`, `numpy`, `statsmodels` (`adfuller`, `ARIMA`, `SARIMAX`), `matplotlib`.

---

## 3. Tiêu chí Nghiệm thu (Acceptance Criteria)

- Chia train/test đúng thứ tự thời gian 80/20, tuyệt đối không shuffle.
- Ghi nhận đầy đủ ADF statistic, p-value, AIC, BIC, MAE, RMSE, MAPE từ output chạy thật.
- Có chẩn đoán phần dư và trả lời đầy đủ các câu hỏi lý thuyết & phân tích trong `walkthrough.md`.
