# Walkthrough — Lab 2: Kiểm định ADF & Mô hình ARIMA / SARIMA

## Section 1: Spec & Baseline Setup

### 1.0. Tóm tắt Cách hiểu Đề & Hợp đồng Dữ liệu
- **Dataset theo đề gốc:** Monthly Retail Sales (`a10.csv`) cho bài chính và AirPassengers (`airline-passengers.csv`) cho bài nâng cao; cả hai là chuỗi đơn biến theo tháng với mùa vụ `s=12`.
- **Mục tiêu:** Đọc xu hướng/mùa vụ, kiểm định ADF và KPSS, tìm sai phân thường/mùa vụ, dùng ACF/PACF để đề xuất bậc, fit ARIMA/SARIMA, kiểm tra residual và đánh giá forecast.
- **Hợp đồng Anti-Leakage:** Mỗi dataset được chia theo thời gian `Train (80%)` / `Test (20%)`, không shuffle. Chỉ Train được dùng cho EDA tính dừng, decomposition, IQR, lựa chọn bậc và fit; Test chỉ dùng cho forecast metrics.
- **Forecast contract:** Dự báo fixed-origin từ cuối Train trên toàn bộ khối Test. Forecast index phải khớp Test index; không cập nhật model bằng các quan sát Test.
- **Residual contract:** Bỏ initialization burn-in; Ljung-Box hiệu chỉnh `model_df`; flag white-noise yêu cầu cả lag 10 và lag 20 đạt `p >= 0.05`.
- **Ngưỡng chấp nhận:** Mọi metric và p-value phải đến từ run mới có provenance; AIC/BIC không dùng để xếp mô hình khác phép biến đổi hoặc khác sample hiệu lực.

### 1.1. Mô hình Baseline & Ngưỡng Chấp nhận
- **Baseline bài chính:** `ARIMA(1,1,1)`; đối chứng `ARIMA(2,1,1)`, SARIMA mùa vụ 12 và Log-SARIMA.
- **Bài nâng cao:** SARIMA mùa vụ 12 được đánh giá trên holdout AirPassengers và so sánh với ARIMA trên cùng cohort.
- **Nghiệm thu:** Ghi ADF/KPSS, hội tụ, AIC/BIC hợp lệ, residual diagnostics đã hiệu chỉnh và MAE/RMSE/MAPE trên fixed-origin Test. Không đặt trước metric forecast hoặc kết luận trước khi chạy.

### 1.2. Kế hoạch EDA và Feature Engineering

Sau split, phân tích riêng Train của a10 và AirPassengers. Bảng biến đổi gồm raw, log, diff 1, diff 12, diff 1 kết hợp 12 và các biến đổi log tương ứng. So sánh ADF/KPSS, độ lệch chuẩn và số quan sát. Đọc ACF/PACF trên chuỗi đã biến đổi để đề xuất bậc; kiểm tra kết quả bằng residual và forecast.

Với AirPassengers, thêm ứng viên d=0, D=1, s=12 để đối chiếu với d=1 khi sai phân mùa vụ đã có bằng chứng phù hợp trên Train.

### 1.3. Baseline và kế hoạch P3

Đối chứng seasonal naive dự báo bằng giá trị 12 tháng trước. Dùng ba cửa sổ validation mở rộng, mỗi cửa sổ 12 tháng trong Train. Xếp ứng viên hội tụ theo RMSE trung bình, ghi thêm MAE và MAPE. AirPassengers có ứng viên d=0, D=1 với intercept. Đánh giá Test từ cuối Train và ghi rõ Test đã được quan sát ở run v14.

---

## Section 2: Kết quả P2

Biểu đồ ACF/PACF AirPassengers sau sai phân mùa vụ được tạo cùng run mới
trong `plots/`. Với v15, báo cáo dùng ảnh bổ sung từ cùng tập Train trong
`notebooks/assets/`. KPSS có thể trả về biên tra bảng 0.01 hoặc 0.1;
hiển thị tương ứng bằng dấu ≤ hoặc ≥. Các giá trị số gốc vẫn dùng cho kiểm định.

Nguồn số liệu là run `lab02_v15` trong `outputs/runs/lab02_v15/metrics/summary.json`.

### a10 — EDA trên Train

Train có 163 tháng từ 1991-07-01 đến 2005-01-01. Trung bình 8.4765, độ lệch chuẩn 3.9393, trung vị 7.4572. Trung bình trượt 12 tháng cuối là 15.5478.

IQR đánh dấu 1 điểm ngoài khoảng [-3.5716, 19.9783]. Các điểm được giữ nguyên để tránh làm biến dạng chuỗi. Đối chiếu trung vị theo tháng chỉ cung cấp ngữ cảnh vì xu hướng cũng có thể ảnh hưởng.

- 2005-01-01: giá trị 20.7787, trung vị cùng tháng trên Train 9.595.

Thống kê theo tháng

| Tháng | Số điểm | Mean | Median | Std |
|---:|---:|---:|---:|---:|
| 1 | 14 | 11.409 | 9.595 | 5.0516 |
| 2 | 13 | 6.4083 | 5.9183 | 2.727 |
| 3 | 13 | 7.2613 | 6.5345 | 3.1054 |
| 4 | 13 | 7.2443 | 6.6757 | 3.0609 |
| 5 | 13 | 7.9301 | 7.0642 | 3.5338 |
| 6 | 13 | 7.8207 | 7.3834 | 3.3233 |
| 7 | 14 | 8.2227 | 7.4322 | 3.8737 |
| 8 | 14 | 8.1717 | 7.0684 | 3.7696 |
| 9 | 14 | 8.3089 | 7.7631 | 3.8956 |
| 10 | 14 | 8.936 | 8.0401 | 4.2561 |
| 11 | 14 | 9.0781 | 7.9971 | 4.2617 |
| 12 | 14 | 10.519 | 10.3276 | 4.2993 |

So sánh phân rã trên thang gốc

| Phương pháp | Residual Std | Residual MAE | ACF(12) |
|---|---:|---:|---:|
| stl | 0.402 | 0.234 | 0.1686 |
| classical_multiplicative | 0.4152 | 0.2947 | 0.3677 |
| classical_additive | 0.5464 | 0.4178 | 0.5759 |

### Feature Engineering

| Biến đổi | Số điểm | Std | ADF p | KPSS p |
|---|---:|---:|---:|---:|
| raw | 163 | 3.9393 | 0.9989 | 0.01 |
| log | 163 | 0.4757 | 0.6931 | 0.01 |
| diff1 | 162 | 1.5951 | 0.428 | 0.1 |
| diff12 | 151 | 0.6899 | 0.9402 | 0.01 |
| diff1_diff12 | 150 | 0.7359 | 2.283e-14 | 0.1 |
| log_diff1 | 162 | 0.1773 | 0.00472 | 0.1 |
| log_diff12 | 151 | 0.0636 | 0.002069 | 0.1 |
| log_diff1_diff12 | 150 | 0.0777 | 2.362e-16 | 0.1 |

ADF có giả thuyết gốc là có nghiệm đơn vị. KPSS có giả thuyết gốc là tính dừng. P-value KPSS có thể chạm biên bảng tra 0.01 hoặc 0.1.

- Chu kỳ s=12 tương ứng một năm của chuỗi tháng.
- Xét d=1 trên chuỗi gốc ADF p=0.999, KPSS p=0.01 và diff1 ADF p=0.428, KPSS p=0.1.
- Xét D=1 qua diff12 ADF p=0.94, KPSS p=0.01 và diff1_diff12 ADF p=2.28e-14, KPSS p=0.1.
- diff12 chưa có bằng chứng tính dừng đồng thuận từ ADF và KPSS; xem xét d=1, D=1 và đối chiếu với các biến đổi khác.
- Đối chiếu ACF/PACF tại lag thường và bội số của chu kỳ để đề xuất p, q, P, Q. Kiểm tra các ứng viên bằng chẩn đoán phần dư và sai số dự báo.

s=12 tương ứng chu kỳ năm của dữ liệu tháng. Xét d=1, D=1 vì sai phân kết hợp được cả hai kiểm định hỗ trợ, trong khi sai phân mùa vụ riêng chưa có bằng chứng đồng thuận. Sau diff1, ACF vượt dải Bartlett tại các lag mùa vụ [12, 24, 36]. log_diff1 có ADF p=0.00472, KPSS p=0.1. Các bậc AR và MA được đối chiếu với ACF/PACF và chẩn đoán phần dư.

| Chuỗi | ACF vượt dải Bartlett | PACF vượt dải |
|---|---|---|
| diff1 | [1, 11, 12, 24, 36] | [1, 2, 10, 11, 12, 13, 15] |
| diff1_diff12 | [1, 4, 23, 26] | [1, 2, 4, 5, 25, 36] |

![ACF/PACF a10 sau d=1](../outputs/published/lab02/plots/03_a10_acf_pacf_diff1.png)

![ACF/PACF a10 sau sai phân kết hợp](../outputs/published/lab02/plots/04_a10_acf_pacf_seasonal.png)

### AirPassengers — EDA trên Train

Train có 115 tháng từ 1949-01-01 đến 1958-07-01. Trung bình 239.9478, độ lệch chuẩn 91.3478, trung vị 229.0. Trung bình trượt 12 tháng cuối là 376.3333.

IQR đánh dấu 0 điểm ngoài khoảng [-34.0, 510.0]. Các điểm được giữ nguyên để tránh làm biến dạng chuỗi. Đối chiếu trung vị theo tháng chỉ cung cấp ngữ cảnh vì xu hướng cũng có thể ảnh hưởng.


Thống kê theo tháng

| Tháng | Số điểm | Mean | Median | Std |
|---:|---:|---:|---:|---:|
| 1 | 10 | 212.4 | 200.0 | 80.9488 |
| 2 | 10 | 208.7 | 192.0 | 71.2165 |
| 3 | 10 | 241.7 | 235.5 | 83.3521 |
| 4 | 10 | 234.8 | 231.0 | 83.1181 |
| 5 | 10 | 237.0 | 231.5 | 88.609 |
| 6 | 10 | 273.3 | 253.5 | 109.4735 |
| 7 | 10 | 304.6 | 283.0 | 123.2722 |
| 8 | 9 | 282.5556 | 272.0 | 107.6953 |
| 9 | 9 | 250.4444 | 237.0 | 91.0565 |
| 10 | 9 | 219.1111 | 211.0 | 77.9189 |
| 11 | 9 | 192.4444 | 180.0 | 68.595 |
| 12 | 9 | 218.6667 | 201.0 | 75.0317 |

So sánh phân rã trên thang gốc

| Phương pháp | Residual Std | Residual MAE | ACF(12) |
|---|---:|---:|---:|
| stl | 6.0505 | 3.981 | -0.0988 |
| classical_multiplicative | 7.0783 | 5.1607 | 0.2775 |
| classical_additive | 14.2244 | 10.78 | 0.5711 |

### Feature Engineering

| Biến đổi | Số điểm | Std | ADF p | KPSS p |
|---|---:|---:|---:|---:|
| raw | 115 | 91.3478 | 0.9171 | 0.01 |
| log | 115 | 0.3838 | 0.4966 | 0.01 |
| diff1 | 114 | 26.8294 | 0.1061 | 0.1 |
| diff12 | 103 | 15.7674 | 0.01323 | 0.072 |
| diff1_diff12 | 102 | 9.8824 | 1.384e-22 | 0.1 |
| log_diff1 | 114 | 0.1039 | 0.08581 | 0.1 |
| log_diff12 | 103 | 0.0637 | 0.2905 | 0.1 |
| log_diff1_diff12 | 102 | 0.0464 | 0.001719 | 0.1 |

ADF có giả thuyết gốc là có nghiệm đơn vị. KPSS có giả thuyết gốc là tính dừng. P-value KPSS có thể chạm biên bảng tra 0.01 hoặc 0.1.

- Chu kỳ s=12 tương ứng một năm của chuỗi tháng.
- Xét d=1 trên chuỗi gốc ADF p=0.917, KPSS p=0.01 và diff1 ADF p=0.106, KPSS p=0.1.
- Xét D=1 qua diff12 ADF p=0.0132, KPSS p=0.072 và diff1_diff12 ADF p=1.38e-22, KPSS p=0.1.
- diff12 phù hợp tính dừng theo cả ADF và KPSS ở mức 5%; d=0, D=1 là ứng viên cần đối chiếu với d=1, D=1 để tránh sai phân quá mức.
- Đối chiếu ACF/PACF tại lag thường và bội số của chu kỳ để đề xuất p, q, P, Q. Kiểm tra các ứng viên bằng chẩn đoán phần dư và sai số dự báo.

s=12 tương ứng chu kỳ năm của dữ liệu tháng. Ưu tiên kiểm tra d=0, D=1 vì sai phân 12 tháng đã được ADF và KPSS hỗ trợ. d=1, D=1 vẫn là ứng viên đối chiếu; sai phân thêm có thể làm mất thông tin. Sau diff1, ACF vượt dải Bartlett tại các lag mùa vụ [12, 24, 36]. log_diff1 có ADF p=0.0858, KPSS p=0.1. Các bậc AR và MA được đối chiếu với ACF/PACF và chẩn đoán phần dư.

| Chuỗi | ACF vượt dải Bartlett | PACF vượt dải |
|---|---|---|
| diff1 | [1, 4, 8, 12, 24, 36] | [1, 2, 4, 7, 8, 10, 11, 12] |
| diff1_diff12 | [1, 3, 23] | [1, 20, 23] |

![ACF/PACF AirPassengers sau sai phân kết hợp](../outputs/published/lab02/plots/airpassengers_acf_pacf_seasonal.png)

## Section 3: Kiểm chứng dự báo

Các ứng viên được fit trên Train. Sai số dưới đây dùng dự báo fixed-origin trên Test. Các p-value Ljung-Box đã hiệu chỉnh bậc tự do.

| Dataset | Mô hình | MAE | RMSE | MAPE (%) | LB10 p | LB20 p | Hội tụ |
|---|---|---:|---:|---:|---:|---:|---|
| a10 | ARIMA(1, 1, 1) | 3.6667 | 4.6243 | 18.0387 | 0.2691 | 1.009e-21 | True |
| a10 | ARIMA(2, 1, 1) | 3.6702 | 4.6285 | 18.0551 | 0.1904 | 3.488e-22 | True |
| a10 | SARIMA(1, 1, 1)x(1, 1, 1, 12) | 1.5609 | 2.0023 | 9.063 | 0.09314 | 0.6462 | True |
| a10 | Log-SARIMA(1, 1, 1)x(1, 1, 1, 12) | 1.3288 | 1.6768 | 7.2698 | 0.02255 | 0.09904 | True |
| airpassengers | ARIMA(1, 1, 1) | 85.2542 | 97.4996 | 21.2913 | 0.002994 | 7.13e-16 | True |
| airpassengers | SARIMA(1, 1, 1)x(1, 1, 1, 12) | 23.5556 | 30.1418 | 5.0527 | 0.2165 | 0.2649 | True |
| airpassengers | SARIMA(1, 0, 1)x(1, 1, 1, 12) | 38.2442 | 44.8131 | 8.3349 | 0.2347 | 0.08455 | True |
| airpassengers | SARIMA(1, 0, 1)x(1, 1, 1, 12) [intercept] | 22.4982 | 28.9908 | 4.8314 | 0.4233 | 0.3169 | True |

### a10 — Validation trên Train

Ứng viên theo RMSE trung bình là `SARIMA(1, 1, 1)x(1, 1, 1, 12)`. Hội tụ khi fit toàn Train: True.

| Ứng viên | Đủ điều kiện | RMSE | MAE | MAPE (%) |
|---|---|---:|---:|---:|
| SARIMA(1, 1, 1)x(1, 1, 1, 12) | True | 1.0298 | 0.9002 | 6.4388 |
| Seasonal naive | True | 1.5077 | 1.388 | 9.7734 |
| ARIMA(1, 1, 1) | True | 2.6022 | 2.097 | 16.104 |
| ARIMA(2, 1, 1) | True | 2.6024 | 2.097 | 16.1044 |
| Log-SARIMA(1, 1, 1)x(1, 1, 1, 12) | False | None | None | None |

Test của ứng viên được chọn {'MAE': 1.5609, 'RMSE': 2.0023, 'MAPE': 9.063, 'max_abs_error': 4.2006, 'max_error_date': '2006-02-01'}. Seasonal naive {'MAE': 4.2564, 'RMSE': 5.1865, 'MAPE': 20.0973, 'max_abs_error': 10.225, 'max_error_date': '2008-04-01'}.

![Validation a10](../outputs/published/lab02/plots/validation_a10.png)

![Phần dư a10](../outputs/published/lab02/plots/residuals_a10_selected.png)

### airpassengers — Validation trên Train

Ứng viên theo RMSE trung bình là `SARIMA(1, 0, 1)x(1, 1, 1, 12) [intercept]`. Hội tụ khi fit toàn Train: True.

| Ứng viên | Đủ điều kiện | RMSE | MAE | MAPE (%) |
|---|---|---:|---:|---:|
| SARIMA(1, 0, 1)x(1, 1, 1, 12) [intercept] | True | 16.6704 | 13.9202 | 4.0202 |
| SARIMA(1, 1, 1)x(1, 1, 1, 12) | True | 23.342 | 20.7508 | 6.3116 |
| Seasonal naive | True | 39.6721 | 37.3056 | 11.0199 |
| ARIMA(1, 1, 1) | True | 88.786 | 78.6151 | 24.6769 |
| SARIMA(1, 0, 1)x(1, 1, 1, 12) | True | 171.2878 | 151.0925 | 43.2452 |

Test của ứng viên được chọn {'MAE': 22.4982, 'RMSE': 28.9908, 'MAPE': 4.8314, 'max_abs_error': 74.2716, 'max_error_date': '1960-07-01'}. Seasonal naive {'MAE': 64.7586, 'RMSE': 75.2339, 'MAPE': 14.0379, 'max_abs_error': 139.0, 'max_error_date': '1960-08-01'}.

![Validation airpassengers](../outputs/published/lab02/plots/validation_airpassengers.png)

![Phần dư airpassengers](../outputs/published/lab02/plots/residuals_airpassengers_selected.png)

Kết quả holdout mô tả hiệu quả của các ứng viên định trước. Cờ white noise yêu cầu cả hai lag 10 và 20 có p >= 0.05. AIC/BIC khác thang biến đổi không so sánh trực tiếp. Test đã được xem ở v14 nên kết quả mới mang tính đối chiếu lịch sử.

## Tái lập

Chạy `python scripts/reproduce_results.py --run-id <run_id_moi>` từ thư mục lab. Chọn run trong `config/publication.json`, chạy `python scripts/publish_artifacts.py`, `python scripts/generate_html_report.py` và `python scripts/sync_notebooks.py --execute`. Chạy `python scripts/update_walkthrough.py` để cập nhật tài liệu này.
