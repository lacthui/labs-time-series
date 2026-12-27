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
- **Tinh chỉnh báo cáo HTML & Kiểm chứng bổ sung:**
  - Tổ chức báo cáo HTML bám sát đúng cấu trúc 5 bài + Bài nâng cao của đề gốc; tách rõ Bài 5 thành 5 tiểu mục `5.1 -> 5.5`.
  - Hiển thị 16 biểu đồ cốt lõi theo bố cục 1 cột full-width (`max-height: 760px`), loại bỏ các biểu đồ trùng nội dung.
  - Bỏ cột/nội dung KPSS và các phép sai phân phụ (`diff12`, `log_diff1`) khỏi báo cáo HTML (vẫn giữ nguyên hàm kiểm định trong `src/` và `tests/`); chuẩn hóa nhãn tiếng Việt cho các chuỗi biến đổi.
  - Bổ sung bảng kiểm tra thực đo Mean/Variance (nửa đầu vs nửa sau) và đối chứng sai phân bậc 2 (`d = 2`) tại Bài 3 để làm rõ hiện tượng over-differencing, đồng thời nêu rõ gợi ý tham số `d = 1` cho `ARIMA` và mở rộng `s = 12, d = 1, D = 1` cho `SARIMA` tại Bài 3 và Bài 4.

---

## 3. Tiêu chí Nghiệm thu (Acceptance Criteria)

- Chia train/test đúng thứ tự thời gian 80/20, tuyệt đối không shuffle.
- Ghi nhận đầy đủ ADF statistic, p-value, AIC, BIC, MAE, RMSE, MAPE từ output chạy thật.
- Có chẩn đoán phần dư và trả lời đầy đủ các câu hỏi lý thuyết & phân tích trong `walkthrough.md`.
- Bộ kiểm thử tự động `pytest labs/lab02/tests -v` đạt 100% pass (25/25).

---

## 4. Prompting Log (Nhật ký Yêu cầu & Phản hồi Tinh chỉnh)

| Phiên | Yêu cầu từ người dùng | Quyết định kỹ thuật & Kết quả |
|---|---|---|
| 1 | Kiểm tra chất lượng nhánh `lab2` mới pull về và sửa các lỗi còn tồn đọng | Fast-forward pull `c8e886b..d9e3516` xác nhận 4 lỗi thống kê cũ đã được khắc phục; sửa thêm lỗi headless Matplotlib backend (`matplotlib.use("Agg")`) trong `src/evaluation/plots.py`, đạt `25/25 pytest passed`. |
| 2 | Báo cáo HTML trước đó thiếu artifact, bố cục chưa đẹp, bị trùng ảnh và lưới 2 cột làm ảnh quá nhỏ | Loại bỏ 4 ảnh trùng (`residuals_a10_selected`, `eda_a10_train`, `features_a10_train`, `airpassengers_raw_train`), chuyển toàn bộ biểu đồ sang 1 cột full-width to rõ, sửa CSS cho thẻ Q&A và thanh lộ trình 1 hàng. |
| 3 | Bám sát đúng 5 bài trong `DESCRIPTION.md`, bỏ KPSS, không bày nhiều sai phân phụ | Bỏ toàn bộ KPSS (`0` lần xuất hiện trong text HTML) và sai phân phụ khỏi HTML; tách rõ Bài 5 thành `5.1 -> 5.5`; đổi nhãn chuỗi sang tiếng Việt; tinh gọn còn 16 biểu đồ cốt lõi. |
| 4 | Kiểm tra thực tế Mean/Var, thử sai phân bậc 2 (`d = 2`) và ghi rõ gợi ý `s = 12, d = 1, D = 1` | Chạy đo thực tế trên Train `a10`: `d = 2` đạt `ADF p = 2.13e-14` nhưng `Var` tăng vọt `2.54 -> 6.73` (`2.65x`, `ARIMA(1,2,1)` kém hơn `ARIMA(1,1,1)`). Đưa bảng đối chứng vào Bài 3 và nêu rõ gợi ý `ARIMA (d = 1)` cùng mở rộng `SARIMA (s = 12, d = 1, D = 1)` ở Bài 4. |
