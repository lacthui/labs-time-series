# Tài Liệu Vấn Đáp & Phản Biện Chuyên Sâu — Lab 1 (Chương 1 & Chương 2 Time-Series)

Tài liệu tổng hợp câu trả lời chuẩn cho **12 câu hỏi ôn tập cuối Chương 2**, **23 câu hỏi phản biện chuyên sâu** (bám sát giáo trình `docs/Time Series/chapter1.pdf`, `chapter2.pdf` và thực nghiệm Lab 1 `run_20261217T010539Z`).

> **Hướng dẫn tick ôn tập:**
> - Với mỗi câu hỏi bên dưới, thử tự trả lời rồi đối chiếu với phần đáp án ngay dưới câu đó.
> - Nếu đã hiểu rõ và trả lời trôi chảy (clear), hãy đánh dấu hoàn thành bằng cách sửa `- [ ]` thành `- [x]` (hoặc click trực tiếp vào ô vuông trên GitHub / VSCode Preview).

---

## Phần A — Trả lời Nhanh 12 Câu hỏi Ôn tập Cuối Chương 2 (Lý thuyết + Dẫn chứng Lab 1)

- [ ] **Câu 1:** Tự tương quan (Autocorrelation) là gì? Giúp nhận diện điều gì?
   - Là mức độ tương quan tuyến tính giữa chuỗi tại thời điểm $t$ ($y_t$) và chính nó tại các độ trễ $t - k$ ($y_{t-k}$): $\rho_k = \frac{Cov(y_t, y_{t-k})}{Var(y_t)} \in [-1, 1]$.
   - Giúp nhận diện: (a) tính "nhớ" ngắn hạn ở lag nhỏ (1–3 -> AR); (b) **Xu hướng (Trend)** khi lag lớn vẫn có ACF cao (giảm chậm); (c) **Mùa vụ (Seasonality)** khi ACF nhô đỉnh đều đặn theo chu kỳ $s$.

- [ ] **Câu 2:** Sự khác nhau giữa ACF và PACF? Lag quan trọng hiểu thế nào?
   - **ACF** đo tương quan *tổng hợp* (gồm cả ảnh hưởng gián tiếp qua các lag trung gian).
   - **PACF** đo tương quan *"thuần" / trực tiếp* giữa $y_t$ và $y_{t-k}$ sau khi đã loại bỏ ảnh hưởng của các lag trung gian $1, \dots, k-1$.
   - **Lag quan trọng** là lag vượt ngoài dải tin cậy 95% và có độ lớn nổi bật. Trên `AirPassengers`: **Lag 1** (`ACF = 0.948`, PACF lớn nhất) và **Lag 12** (`ACF = 0.760`; hệ số tương quan **Pearson trên Lag Scatter Plot** `y(t)` vs `y(t-12)` là `r = 0.991`).

- [ ] **Câu 3:** Thế nào là White Noise? Làm sao biết một chuỗi có phải White Noise?
   - Là chuỗi ngẫu nhiên $y_t \sim \mathcal{N}(0, \sigma^2)$ có `Mean = 0`, `Variance = constant`, các quan sát hoàn toàn độc lập nhau (không có tự tương quan).
   - Nhận biết qua **ACF dải phẳng 95%** ($\pm 1.96/\sqrt{N}$): hầu hết các lag ($\ge 95\%$) nằm gọn trong dải tin cậy. Trong Lab 1, chuỗi White Noise `N=1000` (`mean = -0.0289`, `std = 0.9892`) chỉ có `1/40` lag (`2.5%`, tại lag 1) vượt nhẹ ngưỡng `+/-0.062`.

- [ ] **Câu 4:** Chuỗi White Noise có dùng được để dự báo không? Vì sao?
   - **Không.** Vì các điểm tương lai hoàn toàn độc lập với quá khứ (`ACF ~ 0`), không có quy luật hay mẫu hình lặp lại nào để mô hình học.

- [ ] **Câu 5:** Phân rã chuỗi thời gian gồm những thành phần nào? Ý nghĩa?
   - `Observed`: Chuỗi dữ liệu gốc quan sát được.
   - `Trend`: Chiều hướng tổng quát dài hạn (`AirPassengers` tăng từ `122.55` năm 1949 lên `500.71` năm 1960).
   - `Seasonal`: Dao động lặp lại theo chu kỳ cố định (`12` tháng, biên độ `250.86` ở STL).
   - `Residual / Irregular`: Phần nhiễu còn lại sau khi tách Trend và Seasonal.

- [ ] **Câu 6:** Phân biệt phân rã cộng và phân rã nhân (Additive vs Multiplicative).
   - **Cộng ($Y_t = T_t + S_t + R_t$):** Biên độ mùa vụ không đổi theo thời gian (ví dụ: nhiệt độ, dân số).
   - **Nhân ($Y_t = T_t \times S_t \times R_t$):** Biên độ mùa vụ tỷ lệ thuận với mức độ của Trend — phù hợp với `AirPassengers` (mùa hè 1950 dao động nhỏ, mùa hè 1960 dao động rất mạnh).

- [ ] **Câu 7:** 3 loại lỗi chất lượng dữ liệu phổ biến trong chuỗi thời gian?
   - (1) `Missing values` (thiếu điểm lẻ, thiếu đoạn dài, hoặc thiếu theo pattern như ban đêm); (2) `Outliers / Anomalies` (gai spike đột ngột hoặc lỗi cảm biến); (3) `Irregular intervals / Duplicate timestamps` (khoảng thời gian không đều, trùng hoặc thiếu timestamp). *(Ngoài ra giáo trình Chương 2 còn liệt kê đủ 11 lỗi gồm Noise, Non-stationarity, Latency, Drift, Scaling issues, Edge effects, Timezone/DST.)*

- [ ] **Câu 8:** Các cách xử lý missing values trong chuỗi thời gian?
   - `Forward-fill (ffill)`, `Backward-fill (bfill)` (chỉ dùng cục bộ đầu chuỗi), `Interpolation` (`linear`, `time`, `polynomial`, `spline`), `Model-based imputation` (`ARIMA`, `Kalman Filter`, `Prophet`), hoặc **xóa đoạn bị thiếu** nếu khoảng trống quá dài làm mất ý nghĩa dữ liệu. Tránh điền bằng trung bình toàn cục vì gây rò rỉ dữ liệu tương lai.

- [ ] **Câu 9:** Rolling mean được dùng để kiểm tra điều gì?
   - Kiểm tra sự ổn định của kỳ vọng cục bộ theo thời gian (kết hợp `rolling std` để kiểm tra **tính dừng — stationarity**). Trên `AirPassengers`, cả Rolling Mean và Rolling Std (`window=12`) đều tăng dần -> chuỗi **không dừng**.

- [ ] **Câu 10:** Biểu đồ ACF giúp nhận biết mùa vụ như thế nào?
    - Khi chuỗi có mùa vụ chu kỳ $s$, biểu đồ ACF xuất hiện các **"đỉnh" lặp lại đều đặn** tại các lag bội số của $s$ (ví dụ `lag = 12` cho dữ liệu tháng, `lag = 7` cho dữ liệu ngày, `lag = 24` cho dữ liệu giờ).

- [ ] **Câu 11:** Khi Residual của decomposition giống White Noise có ý nghĩa gì?
    - Nghĩa là phép phân rã đã **tách sạch toàn bộ Trend và Seasonality**, phần còn lại chỉ là nhiễu ngẫu nhiên thuần túy, không bỏ sót quy luật ẩn. Nếu Residual vẫn còn cấu trúc (tự tương quan cao), mô hình hoặc phép phân rã đang thiếu thông tin.

- [ ] **Câu 12:** Vì sao trực quan hóa là bước quan trọng trong phân tích chuỗi thời gian?
    - Giúp nhận diện trực tiếp Trend, Seasonality, Cyclic, thay đổi phương sai, đứt gãy `NaN`, `Outliers` và hỗ trợ chọn đúng phép biến đổi (log/differencing) cùng kiến trúc mô hình (ARIMA/SARIMA/ML/DL).

---

## Phần B — 23 Câu hỏi Phản biện Chuyên sâu (Theo Giáo trình Chương 1–2 & Lab 1)

### Nhóm 1: Khái niệm Nền tảng & Tính dừng (Chương 1)

- [ ] **Câu 1: Theo Chương 1, một chuỗi thời gian cần thỏa mãn mấy điều kiện để được xem là "dừng" (Stationary)? `AirPassengers` vi phạm điều kiện nào?**
- **Trả lời:** Cần đủ **3 điều kiện**: (1) Giá trị kỳ vọng (mean) không đổi theo thời gian; (2) Phương sai (variance) không đổi theo thời gian; (3) Tự tương quan không đổi theo thời gian (chỉ phụ thuộc độ trễ $k$).
- `AirPassengers` vi phạm cả điều kiện (1) và (2): Rolling Mean tăng từ ~120 lên ~500, đồng thời Rolling Std (và biên độ mùa vụ) phình to dần theo thời gian.

- [ ] **Câu 2: Phân biệt `Seasonality` (Mùa vụ) và `Cyclic` (Tính chu kỳ không đều)?**
- **Trả lời:**
  - `Seasonality`: Các mẫu lặp lại theo **chu kỳ cố định và biết trước** gắn với lịch (24 giờ, 7 ngày, 12 tháng, 4 quý). Ví dụ: `AirPassengers` luôn đạt đỉnh vào tháng 7–8.
  - `Cyclic`: Các dao động tăng/giảm dài hạn nhưng **không có chu kỳ cố định** (thường kéo dài nhiều năm), ví dụ: chu kỳ kinh tế khủng hoảng – phục hồi.

- [ ] **Câu 3: Vì sao trong bài toán Time-Series tuyệt đối không được `shuffle` dữ liệu khi chia Train/Test hay dùng `KFold` ngẫu nhiên?**
- **Trả lời:** Vì đặc trưng quan trọng nhất của chuỗi thời gian là **tính phụ thuộc theo trình tự thời gian** (Causality). Nếu shuffle ngẫu nhiên, dữ liệu tương lai sẽ lọt vào tập Train (Lookahead Bias / Data Leakage), khiến mô hình đạt điểm cao giả tạo lúc đánh giá nhưng thất bại ngoài thực tế. Phải chia theo thời gian (`80/20` hoặc `70/15/15`) và dùng **`TimeSeriesSplit` (rolling/expanding windows)** cho cross-validation.

- [ ] **Câu 4: Tại sao `AirPassengers` có 144 dòng nhưng bạn nói `Lag 12` là 12 tháng chứ không phải 12 ngày?**
- **Trả lời:** Vì đơn vị thời gian của mỗi dòng trong `AirPassengers` là **1 tháng** (`1949-01-01`, `1949-02-01`..., `freq="MS"`). Do đó `1 lag = 1 bước thời gian = 1 tháng`, nên `lag 12 = 12 tháng = 1 năm`.

---

### Nhóm 2: Toán học ACF/PACF, White Noise & Phân rã (Chương 2)

- [ ] **Câu 5: Giải thích công thức $\rho_k = \frac{Cov(y_t, y_{t-k})}{Var(y_t)}$ và dấu của hệ số tự tương quan.**
- **Trả lời:** Tử số $Cov(y_t, y_{t-k})$ đo mức độ hai thời điểm $y_t$ và $y_{t-k}$ biến thiên cùng chiều hay ngược chiều; mẫu số $Var(y_t)$ chuẩn hóa về đoạn $[-1, 1]$. Nếu $\rho_k \to +1$: cùng tăng/cùng giảm mạnh (quán tính dương); $\rho_k \to -1$: đảo chiều mạnh; $\rho_k \approx 0$: không có quan hệ tuyến tính.

- [ ] **Câu 6: Tại sao trên biểu đồ ACF của `AirPassengers` lúc đầu chỉ thấy ~13 lag vượt vùng xanh, sau chỉnh lại thành 40/40 lag vượt vùng xanh? Cái nào đúng?**
- **Trả lời:** Cả hai đều đúng tùy giả thuyết kiểm định:
  - Mặc định `statsmodels.plot_acf()` bật `bartlett_confint=True`, dùng sai số chuẩn Bartlett **cộng dồn bình phương ACF của các lag trước** ($\pm 1.96\sqrt{(1+2\sum_{i=1}^{k-1}\hat{\rho}_i^2)/N}$), làm vùng xanh loe rộng thành cái phễu (chỉ lag 1–13 vượt phễu) — dùng để xác định bậc $q$ của `MA(q)`.
  - Ở Bài 2 kiểm định **White Noise**, ta kiểm định giả thuyết $H_0$ với dải phẳng $\pm 1.96/\sqrt{N}$ ($\pm 0.163$ với $N=144$). Đặt `bartlett_confint=False` giúp biểu đồ khớp 100% với số liệu `40/40` lags vượt ngưỡng.

- [ ] **Câu 7: Nếu ACF của `AirPassengers` vượt ngưỡng tới 40 lags, có phải đưa cả 40 lags vào mô hình `AR` không? Đọc ACF/PACF thế nào để gợi ý `ARIMA(p, d, q)`?**
- **Trả lời:** **Không.** ACF kéo dài do hiệu ứng bắc cầu. Ta nhìn **`PACF`** để chọn bậc `p` cho `AR(p)` (trên `AirPassengers`, PACF cắt mạnh sau lag 1–2 và lag 12–13).
- Quy tắc gợi ý (Chương 2): ACF giảm chậm -> cần sai phân `d` để khử trend; PACF cắt cụt ở lag $p$ -> chọn `AR(p)`; ACF cắt cụt ở lag $q$ -> chọn `MA(q)`; có đỉnh lặp tại lag `12` -> nâng lên `SARIMA(p,d,q)(P,D,Q,12)`.

- [ ] **Câu 8: Phân biệt `Residual` và `White Noise`? Nếu `Residual` không giống `White Noise` thì có hại gì?**
- **Trả lời:** `Residual` là **cái còn thừa lại** (`Observed - Trend - Seasonal` hoặc `y - y_hat`), còn `White Noise` là **tiêu chuẩn đích** để kiểm định `Residual`. Nếu `Residual` không giống White Noise (vẫn còn tự tương quan ở nhiều lag) -> phép phân rã/mô hình đang **bỏ sót quy luật ẩn (underfitting)**, dẫn đến dự báo bị lệch hệ thống và sai số cao hơn mức tối ưu.

- [ ] **Câu 9: Tại sao cùng phân rã `AirPassengers`, `STL` lại có phần dư sạch hơn `Classical Multiplicative` (`16.7%` vs `62.5%` lags vượt ngưỡng)?**
- **Trả lời:** `Classical Multiplicative` dùng trung bình trượt cố định và **ép 12 hệ số mùa vụ lặp lại y hệt nhau qua mọi năm**. Ngược lại, `STL (robust=True)` dùng hồi quy cục bộ Loess, **cho phép biên độ sóng mùa vụ thay đổi dần theo thời gian** và kháng outlier tốt hơn, nên lọc sạch quy luật mùa vụ khỏi `Residual` hơn hẳn. *(Lưu ý phản biện: `STL` của `statsmodels` mặc định là dạng **cộng tính**; vì `AirPassengers` có phương sai phình theo Trend, cách chuẩn nhân tính là chạy `STL(np.log(y))` — `Log-STL` để khử hiện tượng phình phương sai ở cuối chuỗi).*

- [ ] **Câu 10: Nhược điểm nào xảy ra ở 2 đầu chuỗi khi dùng Moving Average trong Classical Decomposition hay Rolling Mean? (Edge Effects)**
- **Trả lời:** Đó là **Hiệu ứng biên (Edge Effects)** được nêu ở Chương 2: khi tính rolling window (`w=12`) hoặc moving average đối xứng, vài điểm đầu và cuối chuỗi sẽ bị `NaN` (thiếu cửa sổ) hoặc ước lượng kém ổn định hơn vùng giữa. Trong Lab 1, `seasonal_decompose` dùng `extrapolate_trend="period"` để ngoại suy lấp đầy vùng biên, còn `rolling(12)` để khuyết 11 điểm đầu.

---

### Nhóm 3: 11 Vấn đề Chất lượng Dữ liệu & Chiến lược Xử lý (Chương 2)

- [ ] **Câu 11: Ngoài `Missing values` và `Outliers` đã làm trong Lab 1, Chương 2 còn cảnh báo những lỗi chất lượng dữ liệu nào trong thực tế?**
- **Trả lời:** Tổng cộng có **11 vấn đề**: (1) Missing values; (2) Outliers/Anomalies; (3) Noise/Measurement Errors; (4) Non-stationarity (structural breaks); (5) Irregular intervals (khoảng thời gian không đều); (6) Latency/Delayed recording (trễ ghi nhận từ IoT/mạng); (7) **Drift** (Concept drift & Data drift — phát hiện bằng ADWIN, KS-test, PSI); (8) Duplicate timestamps; (9) Scaling issues (đổi đơn vị °C/°F, ghép nhiều nguồn); (10) Edge effects; (11) Timezone / Daylight Saving Time (DST làm lặp giờ hoặc nhảy giờ).

- [ ] **Câu 12: Nếu gặp `Irregular intervals` (khoảng thời gian không đều) hoặc `Duplicate timestamps` thì xử lý thế nào trước khi chạy Lab 1?**
- **Trả lời:**
  - Với `Duplicate timestamps`: Nhóm theo timestamp và tổng hợp bằng `mean`, `sum` hoặc lấy giá trị mới nhất tùy bài toán (cảm biến vs doanh thu).
  - Với `Irregular intervals`: Dùng **`Resampling`** (ví dụ `resample('1ME').mean()` hoặc `resample('1h').mean()`) hoặc **`reindex` theo timeline chuẩn** rồi mới áp dụng imputation.

- [ ] **Câu 13: Tại sao chuỗi gốc `AirPassengers` sạch (`0` NaN, `0` outlier) mà Bài 4 vẫn có 8 NaN và 3 Outliers?**
- **Trả lời:** Với `Q1 = 180`, `Q3 = 360.5`, ngưỡng trên IQR của **chuỗi gốc sạch** là `631.25 > Max = 622` nên dữ liệu gốc không có outlier và có đủ `144/144 non-null`. Để kiểm chứng quy trình làm sạch của Bài 4, pipeline chèn có kiểm soát `8` NaN (tránh index 0 để `ffill` hợp lệ) và `3` gai outlier (`> 850`; lúc này ngưỡng trên IQR của chuỗi đã chèn lỗi là `633.9`).

- [ ] **Câu 14: Tại sao ở Bài 4 bạn phát hiện Outlier bằng `IQR` TRƯỚC rồi mới xử lý Missing bằng `ffill`/`interpolate`?**
- **Trả lời:** Vì nếu điền missing trước khi lọc outlier (nhất là khi có điểm `NaN` đứng cạnh một outlier), `ffill` sẽ **sao chép giá trị outlier sang điểm bị thiếu**, còn `interpolate` sẽ kéo đường nội suy vọt lên bất thường. Phát hiện bằng **IQR (`1.5x`) trước** trên chuỗi có `NaN` (`detect_outliers_iqr` tự gọi `.dropna()`) giúp bắt sạch `3/3` outlier, đưa chúng về `NaN` rồi mới điền khuyết một lần.

- [ ] **Câu 15: Trong thực tế, khi phát hiện một điểm `Outlier` (ví dụ doanh số tăng vọt gấp 5 lần), có phải lúc nào cũng xóa hoặc thay thế nó không?**
- **Trả lời:** **Không.** Theo Chương 2, phải phân biệt:
  - Nếu là **lỗi cảm biến / nhập liệu sai** -> thay thế bằng median cửa sổ, interpolate hoặc clip (Winsorization).
  - Nếu là **sự kiện đặc biệt có thật** (ví dụ: Black Friday, Tết, công bố kết quả kinh doanh) -> **giữ nguyên** hoặc đánh dấu bằng biến cờ (`holiday_flag` / `is_event`) để mô hình học quy luật, tránh làm mất tín hiệu quan trọng.

- [ ] **Câu 16: Khi nào KHÔNG nên dùng `Forward-fill` hay `Interpolation` cho Missing values?**
- **Trả lời:**
  - Khi chuỗi bị **thiếu nguyên một đoạn dài (long gaps)** -> `ffill` tạo ra đường thẳng nằm ngang vô nghĩa suốt nhiều kỳ, còn `interpolate` tự bịa ra xu hướng giả -> lúc này nên cắt bỏ đoạn lỗi hoặc dùng model-based imputation (`Kalman Filter`, `Prophet`).
  - Ngoài ra, `Time Interpolation` sử dụng cả điểm tương lai ($t+1$) để nội suy cho điểm quá khứ ($t$), nên không được dùng trực tiếp trên tập Test khi đánh giá dự báo nhân quả (online forecasting).

---

### Nhóm 4: Trực quan hóa, Thư viện & Chuyển tiếp Mô hình (Chương 1–2 & Lab 1)

- [ ] **Câu 17: Tại sao trên biểu đồ Histogram của `AirPassengers` có 144 tháng mà cột cao nhất trục Y chỉ tới 18?**
- **Trả lời:** Histogram chia khoảng giá trị hành khách (`104–622`) thành `15` cột (bins) và đếm số tháng rơi vào từng khoảng. Cột cao nhất là `18` nghĩa là có 18 tháng (trong 144 tháng) đạt mức `~173–207` hành khách; tổng chiều cao của cả 15 cột bằng đúng `144` tháng.

- [ ] **Câu 18: Biểu đồ `Seasonal Plot` và `Heatmap (Tháng x Năm)` bổ sung thêm thông tin gì mà `Line Chart` đơn thuần khó thấy nhanh?**
- **Trả lời:** `Line Chart` cho thấy xu hướng tăng tổng thể nhưng khó so sánh trực tiếp cùng một tháng qua 12 năm. `Seasonal Plot` xếp chồng 12 năm lên cùng trục 1..12 để thấy mọi năm đều đạt đỉnh vào **tháng 7–8** và đáy vào **tháng 11**; còn `Heatmap` (có số liệu từng ô) giúp nhìn ngay cả hai chiều: đậm dần từ trái sang phải (Trend 1949 -> 1960) và đậm nhất ở hàng tháng 7–8 (cao nhất `622` vào 07/1960).

- [ ] **Câu 19: Tại sao ở Bài 1–3 chỉ cần dùng `Statsmodels`, còn sang Lab 3–4 phải chuyển sang `XGBoost` và `PyTorch LSTM`?**
- **Trả lời:** Theo bảng tổng hợp thư viện Chương 1:
  - `Statsmodels` (`ARIMA`/`SARIMA`) mạnh về giải thích thống kê cho **chuỗi đơn biến ngắn/trung bình**, nhưng khó mở rộng khi dữ liệu rất dài, quan hệ phi tuyến phức tạp hoặc có nhiều biến ngoại sinh (thời tiết, lịch).
  - `XGBoost` xử lý cực mạnh dữ liệu dạng bảng phi tuyến (từ lag/rolling features, `TimeSeriesSplit`).
  - `PyTorch LSTM` tự học được phụ thuộc dài hạn (long-term dependency) trên Tensor 3D `(Batch, Lookback, Features)` cho bài toán **đa biến**.

- [ ] **Câu 20: Sau kết quả Lab 1, nếu đưa `AirPassengers` sang Lab 2 để dự báo bằng `SARIMA`, cần làm những bước chuẩn bị nào?**
- **Trả lời:** (1) Chia **chronological split `80/20`** (không shuffle); (2) Kiểm định **ADF** xác nhận chuỗi gốc không dừng; (3) Áp dụng biến đổi `log` (ổn định phương sai phình to) hoặc sai phân thường **`d = 1`** (khử Trend) kết hợp sai phân mùa vụ **`D = 1, s = 12`** (khử mùa vụ); (4) Kiểm tra lại ACF/PACF của chuỗi đã dừng để chọn `(p, q)(P, Q, 12)` và kiểm định phần dư sau fit xem đã đạt chuẩn **White Noise** chưa.

- [ ] **Câu 21: Tại sao biên độ dải xanh là `+/-0.163` mà lại gọi là "dải tin cậy 95%", và khi các lag nằm hoàn toàn trong dải này thì không còn thông tin gì để khai thác?**
- **Trả lời:**
  - `95%` là **xác suất**: nếu chuỗi thực sự là White Noise, 95% số lần lấy mẫu giá trị ACF sẽ rơi vào khung xanh (chỉ 5% vô tình vọt ra ngoài); còn `+/-0.163` là **ngưỡng biên độ của hệ số ACF** ứng với $N=144$ ($\pm 1.96/\sqrt{144}$). Với $N=1000$, độ tin cậy vẫn là 95% nhưng biên độ co lại còn `+/-0.062`.
  - Mọi dao động nhỏ nằm bên trong `[-0.163, +0.163]` chỉ là sai số ngẫu nhiên do cỡ mẫu hữu hạn — về mặt thống kê tương đương **`ACF = 0`** (quá khứ và tương lai độc lập nhau), nên không có quy luật nào để mô hình khai thác.

- [ ] **Câu 22: Tại sao khi tra bảng xác suất chuẩn tắc (Z-table) để ra `1.96` lại lấy `1 - 0.05 / 2 = 0.975`?**
- **Trả lời:**
  - **Chia 2 (`0.05 / 2 = 0.025`):** Vì kiểm định ACF là kiểm định **2 phía** (có thể vượt ngưỡng ở cả phía dương lẫn phía âm), nên 5% sai số ngoài vùng tin cậy 95% phải chia đều cho 2 đuôi trái và phải (mỗi đuôi 2.5%).
  - **Lấy `1 - 0.025 = 0.975`:** Vì bảng Z-table đọc **diện tích tích lũy từ mép trái cùng ($-\infty$) chạy sang phải** tới điểm $+Z$, bao gồm đuôi trái (`2.5%`) + vùng giữa (`95%`) = `97.5%`. Tra ô `.97500` trên bảng Z-table (hàng `1.9`, cột `.06`) thu được `Z = 1.96`.

- [ ] **Câu 23: Tại sao Bài 1 dùng Biểu đồ Cột trung bình & Boxplot theo từng Năm (`1949–1960`) thay cho Histogram 15 cột?**
- **Trả lời:** Vì `AirPassengers` có 144 tháng (12 năm x 12 tháng), việc gom thành 15 cột Histogram dễ gây hiểu nhầm trục Y (`18` tháng trong 1 cột). Vẽ Bar Chart & Boxplot theo từng năm (`1949–1960`) vừa giữ đúng 12 mốc năm trực quan, vừa chứng minh ngay cả **Trend tăng đều (`127 -> 476` khách/tháng)** lẫn **phương sai (chiều cao hộp IQR) phình to dần theo thời gian**.

---

## Phần C — Bảng Tra cứu Nhanh Số liệu Thực đo (`run_20261217T010539Z`)

| Hạng mục | Chỉ số / Giá trị thực đo |
|---|---|
| Dataset `AirPassengers` | `144` tháng (`1949-01-01` -> `1960-12-01`), `Min=104`, `Max=622`, `Mean=280.30`, `Median=265.5`, `Std=119.97` |
| `ACF/PACF` (`nlags=40`) | Ngưỡng 95% phẳng: `+/-0.1633`; `40/40` lags ACF vượt ngưỡng; `ACF(1)=0.948`, `ACF(12)=0.760`; Lag Plot `r_1=0.960`, `r_12=0.991` |
| `White Noise` (`N=1000, seed=42`) | `Mean=-0.0289`, `Std=0.9892`, Ngưỡng 95% phẳng: `+/-0.0620`; `1/40` lag vượt ngưỡng (`2.5%` tại lag 1) |
| `STL Decomposition` (`period=12`) | `Trend`: `122.55 -> 500.71`; `Seasonal amplitude`: `250.86`; `Residual`: `mean=0.2741`, `std=6.9164`, ACF vượt ngưỡng `16.7%` |
| `Classical Multiplicative` | `Residual`: `mean=1.0004`, `std=0.0354`, ACF vượt ngưỡng `62.5%` |
| `Data Quality` (Bài 4) | Chèn `8` NaN & `3` outliers (`>850`); ngưỡng trên IQR chuỗi gốc là `631.25`, chuỗi đã chèn lỗi là `633.9`; bắt `3/3` outliers trước -> `ffill` & `interpolate` đưa NaN về `0` |
| `Seasonality` (Bài 5) | Đỉnh mùa vụ ổn định vào **tháng 7–8** (`Max=622` vào 07/1960), đáy vào **tháng 11** |
