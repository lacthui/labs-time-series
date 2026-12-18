# Tài liệu Ôn tập & Vấn đáp Phản biện — Lab 2 (ADF, ARIMA & SARIMA trên `a10.csv`)

> **Quy ước Checklist:** Đọc câu hỏi -> Tự trả lời thành tiếng -> Đối chiếu **Tiêu chí đạt chuẩn để tick `[x]`** ngay sau mỗi câu.

---

## Phần A: Câu hỏi Trọng tâm Đề bài & Cách chọn Tham số `(p, d, q, P, D, Q, s)`

### Câu 1. Giả thuyết $H_0$ của kiểm định ADF là gì? Dựa vào đâu để kết luận chuỗi dừng?
- **Trả lời chuẩn:**
  - $H_0$ (Null Hypothesis): Chuỗi thời gian có nghiệm đơn vị (unit root) -> **Không dừng**.
  - $H_1$ (Alternative): Chuỗi **dừng**.
  - Nếu `p-value < 0.05` (hoặc `ADF Statistic < Critical Value 5%`), ta bác bỏ $H_0$ và kết luận chuỗi dừng. Trên tập Train `a10.csv`, chuỗi gốc có `ADF = 2.2309`, `p-value = 0.9989 > 0.05` -> Không dừng.
- [ ] **Tiêu chí tick `[x]`:** Nêu đúng $H_0$ là *có unit root (không dừng)* và ngưỡng bác bỏ `p-value < 0.05`.

---

### Câu 2. Tại sao sau khi sai phân bậc 1 (`d=1`) trên `a10.csv`, kiểm định ADF vẫn báo `p-value = 0.428` (chưa dừng)? Khi nào mới dừng?
- **Trả lời chuẩn:**
  - Sai phân bậc 1 ($y_t - y_{t-1}$) chỉ loại bỏ được **xu hướng (trend)** tăng dần, nhưng chưa loại bỏ được **tính mùa vụ chu kỳ 12 tháng** rất mạnh của `a10.csv` (vẫn thấy gai ACF rõ ở lag 12, 24, 36).
  - Khi kết hợp thêm sai phân mùa vụ `D = 1, s = 12` ($y'_t - y'_{t-12}$), ADF tụt mạnh xuống `-8.7879` (`p-value = 2.28e-14 < 0.05`) -> chuỗi đạt tính dừng hoàn toàn.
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
  - `D = 1` vì sau khi sai phân `s=12` một lần, chuỗi đạt dừng (`ADF p = 0.0`).
  - Nhìn tại các **lag bội số của `s` (`lag = 12, 24, 36`)**: gai vượt ngưỡng ở `PACF(12)` gợi ý `P = 1`; gai vượt ngưỡng ở `ACF(12)` gợi ý `Q = 1` -> `SARIMA(1,1,1)x(1,1,1,12)`.
- [ ] **Tiêu chí tick `[x]`:** Giải thích được cách nhìn các lag bội số của `s=12` trên ACF/PACF để chọn `P` và `Q`.

---

## Phần B: Câu hỏi Xoáy sâu Đánh giá & Chẩn đoán Mô hình (Bài 5)

### Câu 5. Tại sao tuyệt đối không được shuffle dữ liệu khi chia Train (80%) / Test (20%)?
- **Trả lời chuẩn:**
  - Chuỗi thời gian có **thứ tự phụ thuộc nhân quả theo thời gian** ($y_t$ phụ thuộc $y_{t-1}, y_{t-12}$). Shuffle làm phá hủy cấu trúc chuỗi và gây **rò rỉ dữ liệu tương lai (data leakage)** vào tập Train, khiến kết quả đánh giá bị ảo.
  - Tập Test (20% cuối) dùng để kiểm chứng khả năng dự báo trên tương lai chưa từng thấy.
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
  - Trên `a10.csv`, `ARIMA(1,1,1)` có `Ljung-Box lag 20 p = 0.0` (chưa phải White Noise vì còn sót mùa vụ). Khi nâng lên `SARIMA(1,1,1)x(1,1,1,12)`, `Ljung-Box lag 20 p = 0.4924 > 0.05` -> Phần dư đạt White Noise, `RMSE` giảm từ `4.62` xuống `1.95`.
- [ ] **Tiêu chí tick `[x]`:** Nêu đúng ngưỡng `Ljung-Box p > 0.05` là đạt White Noise và giải pháp bổ sung thành phần mùa vụ `(P, D, Q, s)` khi còn tự tương quan.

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
  - **Rủi ro quá sai phân (Over-differencing):** Nếu ép dùng `d = 2` không cần thiết sẽ làm tăng phương sai phần dư, xuất hiện tự tương quan âm giả ở lag 1 (`ACF(1) ~ -0.5`) và giảm độ chính xác dự báo.
- [ ] **Tiêu chí tick `[x]`:** Nêu đúng điều kiện dùng `d = 2` (xu hướng bậc hai / gia tốc) và cảnh báo tác hại của *over-differencing*.
