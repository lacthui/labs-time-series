# Tài liệu ôn tập và vấn đáp — Lab 2

Số liệu lấy từ `lab02_v15` trong `outputs/published/lab02/metrics/summary.json`. Test đã được xem ở v14.

> **Quy ước Checklist:** Đọc câu hỏi -> Tự trả lời thành tiếng -> Đối chiếu **Tiêu chí đạt chuẩn để tick `[x]`** ngay sau mỗi câu.

---

## Phần A: Câu hỏi Trọng tâm Đề bài & Cách chọn Tham số `(p, d, q, P, D, Q, s)`

### Câu 1. Giả thuyết $H_0$ của kiểm định ADF là gì? Dựa vào đâu để kết luận chuỗi dừng?
- **Trả lời chuẩn:**
  - $H_0$ (Null Hypothesis): Chuỗi thời gian có nghiệm đơn vị (unit root) -> **Không dừng**.
  - $H_1$ (Alternative): Chuỗi **dừng**.
  - Nếu `p-value < 0.05` (hoặc `ADF Statistic < Critical Value 5%`), ta bác bỏ $H_0$ và kết luận chuỗi dừng. Trên tập Train `a10.csv`, chuỗi gốc có `ADF = 2.2309`, `p-value = 0.9989 > 0.05` -> Không dừng; kiểm định chéo KPSS cho `stat = 1.8801`, `p = 0.01 < 0.05` -> cũng bác bỏ giả thuyết dừng.
- [ ] **Tiêu chí tick `[x]`:** Nêu đúng $H_0$ là *có unit root (không dừng)* và ngưỡng bác bỏ `p-value < 0.05`.

---

### Câu 2. Tại sao sau khi sai phân bậc 1 (`d=1`) trên `a10.csv`, kiểm định ADF vẫn báo `p-value = 0.428` (chưa dừng)? Khi nào mới dừng?
- **Trả lời chuẩn:**
  - Sai phân bậc 1 ($y_t - y_{t-1}$) chỉ loại bỏ được **xu hướng (trend)** tăng dần, nhưng chưa loại bỏ được **tính mùa vụ chu kỳ 12 tháng** rất mạnh của `a10.csv` (vẫn thấy gai ACF rõ ở lag 12, 24, 36).
  - Khi kết hợp sai phân mùa vụ `D = 1, s = 12`, ADF có p = 2.28e-14 và KPSS p = 0.10. Hai kiểm định hỗ trợ tính dừng ở mức 5%.
  - Nếu log transform trước khi sai phân bậc 1 (`log_diff1`), ADF `-3.6595` (`p = 0.00472`) và KPSS `p = 0.10` cũng cho thấy chuỗi dừng, nhưng mô hình cuối vẫn dùng `SARIMA` với `D = 1, s = 12` để bắt mùa vụ.
- [ ] **Tiêu chí tick `[x]`:** Giải thích được `d=1` chỉ khử trend, còn mùa vụ `s=12` vẫn làm chuỗi không dừng cho tới khi thêm `D=1`.

---

### Câu 3. Quy tắc nhìn biểu đồ ACF và PACF để chọn `p` và `q` trong `ARIMA(p, d, q)` là gì?
- **Trả lời chuẩn:**
  - Nhìn trên **chuỗi đã dừng** (sau sai phân):
    - **Chọn `p` (bậc AR)** dựa vào **PACF**: đếm số lag đầu tiên vượt ngưỡng tin cậy 95% trước khi cắt cụt (cut-off) về 0.
    - **Chọn `q` (bậc MA)** dựa vào **ACF**: đếm số lag đầu tiên vượt ngưỡng tin cậy 95% trước khi cắt cụt về 0.
  - Nếu cả ACF và PACF đều giảm dần (tail off) sau lag 1–2 -> kết hợp cả AR và MA: thử `ARIMA(1,1,1)` và `ARIMA(2,1,1)`.
- [ ] **Tiêu chí tick `[x]`:** Nhớ đúng cặp ghép **PACF -> `p` (AR)** và **ACF -> `q` (MA)**, không bị nhầm ngược hai biểu đồ.

---

### Câu 4. Cách xác định bộ tham số mùa vụ `(P, D, Q, s)` trong `SARIMA` trên `a10.csv`?
- **Trả lời chuẩn:**
  - `s = 12` vì dữ liệu thu thập theo **tháng** và lặp đỉnh/đáy mỗi năm (12 tháng).
  - Với a10, sai phân 12 tháng riêng có ADF p=0.9402 và KPSS p=0.01. Sai phân kết hợp có bằng chứng thuận lợi hơn. ADF/KPSS thông thường không trực tiếp kiểm định nghiệm đơn vị mùa vụ.
  - Nhìn tại các **lag bội số của `s` (`lag = 12, 24, 36`)**: gai vượt ngưỡng ở `PACF(12)` gợi ý `P = 1`; gai vượt ngưỡng ở `ACF(12)` gợi ý `Q = 1` -> `SARIMA(1,1,1)x(1,1,1,12)`.
- [ ] **Tiêu chí tick `[x]`:** Giải thích được cách nhìn các lag bội số của `s=12` trên ACF/PACF để chọn `P` và `Q`.

---

## Phần B: Câu hỏi Xoáy sâu Đánh giá & Chẩn đoán Mô hình (Bài 5)

### Câu 5. Tại sao tuyệt đối không được shuffle dữ liệu khi chia Train (80%) / Test (20%)?
- **Trả lời chuẩn:**
  - Chuỗi thời gian có **thứ tự phụ thuộc nhân quả theo thời gian** ($y_t$ phụ thuộc $y_{t-1}, y_{t-12}$). Shuffle làm phá hủy cấu trúc chuỗi và gây **rò rỉ dữ liệu tương lai (data leakage)** vào tập Train, khiến kết quả đánh giá bị ảo.
  - Tập Test (20% cuối) dùng đánh giá dự báo. Test của lab đã được xem ở v14 nên kết quả v15 mang tính đối chiếu lịch sử.
- [ ] **Tiêu chí tick `[x]`:** Nêu được cả hai lý do: phá cấu trúc tuần tự và rò rỉ tương lai.

---

### Câu 6. So sánh `AIC` và `BIC` khi chọn giữa `ARIMA(1,1,1)` và `ARIMA(2,1,1)`?
- **Trả lời chuẩn:**
  - Cả `AIC` và `BIC` đều đánh đổi giữa độ khớp dữ liệu (log-likelihood) và độ phức tạp (số tham số `k`); **càng nhỏ càng tốt**.
  - `BIC` phạt nặng số tham số hơn `AIC` (hệ số $\ln(N)$ thay vì $2$). Trên `a10.csv`, `ARIMA(1,1,1)` có `AIC=582.47, BIC=591.73` đều thấp hơn `ARIMA(2,1,1)` (`AIC=584.46, BIC=596.81`) -> Chọn `ARIMA(1,1,1)` vì gọn hơn mà không giảm chất lượng.
- [ ] **Tiêu chí tick `[x]`:** Nêu đúng nguyên tắc *càng nhỏ càng tốt* và `BIC` phạt độ phức tạp nặng hơn `AIC`.

---

### Câu 7. Làm sao biết Residuals (phần dư) có phải White Noise? Nếu phần dư còn tự tương quan thì sửa thế nào?
- **Trả lời chuẩn:**
  - Kiểm tra 3 dấu hiệu: (1) Trung bình phần dư xấp xỉ 0; (2) Các lag ACF của phần dư nằm trong dải tin cậy 95%; (3) Kiểm định **Ljung-Box** cho `p-value > 0.05` (không bác bỏ giả thuyết không có tự tương quan).
  - Trên a10, ARIMA(1,1,1) có LB20 p=1.01e-21. SARIMA có LB10 p=0.0931 và LB20 p=0.6462. RMSE Test tương ứng 4.6243 và 2.0023.
  - AirPassengers có LB10 p=0.4233 và LB20 p=0.3169 ở ứng viên được chọn. ACF phần dư vẫn vượt dải tại lag 23. Hai kiểm định không chứng minh phần dư là white noise.
- [ ] **Tiêu chí tick `[x]`:** Đọc cả hai p-value và kiểm tra ACF phần dư trước khi kết luận.

---

### Câu 8. Trong 3 chỉ số `MAE`, `RMSE`, `MAPE`, chỉ số nào nhạy với Outlier nhất và khi nào `MAPE` bị lỗi?
- **Trả lời chuẩn:**
  - **RMSE** nhạy với outlier/sai số cực đoan nhất vì bình phương sai số $(y_i - \hat{y}_i)^2$ trước khi lấy trung bình. `RMSE` nhỏ chứng tỏ mô hình ít bị các điểm lệch đỉnh lớn.
  - **MAPE** bị chia cho 0 hoặc phình cực lớn khi giá trị thực $y_i$ tiến sát `0`.
- [ ] **Tiêu chí tick `[x]`:** Giải thích đúng cơ chế bình phương của `RMSE` và bẫy mẫu số bằng 0 của `MAPE`.

---

### Câu 9. Khi nào dùng sai phân bậc 2 (`d = 2`)? Vì sao trên `a10.csv` không tăng lên `d = 2` dù `d = 1` chưa dừng?
- **Trả lời chuẩn:**
  - **Khi nào dùng `d = 2`:** Chỉ dùng khi chuỗi có **xu hướng gia tốc / phi tuyến bậc hai (quadratic trend)** — nghĩa là sau sai phân bậc 1 (`d = 1`), chuỗi vẫn còn xu hướng tuyến tính tăng hoặc giảm đều (không phải do mùa vụ) và kiểm định ADF vẫn báo không dừng (`p-value >= 0.05`).
  - **Vì sao `a10.csv` không dùng `d = 2`:** Trên `a10.csv`, `d = 1` chưa dừng là do còn **tính mùa vụ chu kỳ 12 tháng**, nên giải pháp đúng là giữ `d = 1` và thêm **sai phân mùa vụ `D = 1, s = 12`**.
  - **Rủi ro quá sai phân:** Sai phân dư có thể tăng nhiễu, tạo tự tương quan âm tại lag 1 và giảm độ chính xác dự báo. Cần đối chiếu validation theo thời gian.
- [ ] **Tiêu chí tick `[x]`:** Nêu đúng điều kiện dùng `d = 2` (xu hướng bậc hai / gia tốc) và cảnh báo tác hại của *over-differencing*.

---

### Câu 10. KPSS khác ADF thế nào và vì sao cần chạy cả hai? Kết quả trên `a10.csv` ra sao?
- **Trả lời chuẩn:**
  - **ADF:** $H_0$ là chuỗi có nghiệm đơn vị (không dừng); bác bỏ khi `p < 0.05` để kết luận dừng.
  - **KPSS:** $H_0$ là chuỗi dừng; bác bỏ khi `p < 0.05` để kết luận không dừng. Hai kiểm định có giả thuyết không đối lập nên dùng chéo để tránh kết luận phiến diện.
  - Trên `a10.csv` (Train): `train_raw` ADF `p = 0.998907`, KPSS `p = 0.01` -> không dừng; `d=1` ADF `p = 0.427986`, KPSS `p = 0.10` -> ADF chưa dừng do còn mùa vụ; `d=1, D=1, s=12` ADF `p = 2.28e-14`, KPSS `p = 0.10` -> dừng mạnh.
- [ ] **Tiêu chí tick `[x]`:** Nêu đúng hai chiều giả thuyết $H_0$ và đối chiếu được 4 dòng ADF/KPSS trên Train.

---

### Câu 11. Vì sao chọn STL thay vì Classical Decomposition, và xử lý outlier IQR trên Train thế nào?
- **Trả lời chuẩn:**
  - Trên Train `a10.csv`, `STL (robust=True)` có `resid_std = 0.4020`, `resid_mae = 0.2340`, `resid_acf12 = 0.1686`; `Classical Multiplicative` có `resid_std = 0.4152`, `resid_mae = 0.2947`, `resid_acf12 = 0.3677`; `Classical Additive` kém hơn (`resid_std = 0.5464`, `resid_acf12 = 0.5759`). STL lọc mùa vụ tốt hơn vì cho phép thành phần mùa vụ thích ứng theo thời gian.
  - Quy tắc IQR trên Train (`k = 1.5`): `Q1 = 5.2596`, `Q3 = 11.1471`, `IQR = 5.8875`, biên trên `19.9783`; phát hiện `1` điểm `2005-01-01` (`20.7787`).
  - Xử lý `kept_raw`: điểm này là đỉnh mùa vụ thật ở cuối chuỗi Train; cắt biên hoặc `ffill` sẽ làm lệch mức cuối chuỗi mà ARIMA/SARIMA dùng để dự báo.
  - Chọn mô hình theo ba fold validation trên Train. AIC/BIC khác phép biến đổi hoặc dữ liệu hiệu lực cần được diễn giải thận trọng.
- [ ] **Tiêu chí tick `[x]`:** Nêu được số liệu STL vs Classical, ngưỡng IQR, quyết định `kept_raw` và lưu ý AIC.
