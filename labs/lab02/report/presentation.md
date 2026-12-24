# Lab 2 — ADF, ARIMA và SARIMA

Nguồn số liệu là `lab02_v15` trong `outputs/published/lab02/metrics/summary.json`.

## 1. Dữ liệu và đánh giá

Hai chuỗi tháng gồm a10 và AirPassengers. Mỗi chuỗi chia 80% Train và 20% Test theo thời gian. EDA, chọn bậc và fit dùng Train. Dự báo toàn bộ Test từ cuối Train.

## 2. EDA trên Train

| Dataset | Số tháng | Mean | Std | Điểm ngoài IQR |
|---|---:|---:|---:|---:|
| a10 | 163 | 8.4765 | 3.9393 | 1 |
| AirPassengers | 115 | 239.9478 | 91.3478 | 0 |

Đối chiếu IQR với bối cảnh cùng tháng và xem rolling, phân phối theo tháng, phân rã trong báo cáo HTML.

## 3. Feature Engineering

Với a10, sai phân 12 tháng còn ADF p=0.9402 và KPSS p=0.01. Sai phân kết hợp cho ADF p=2.28e-14 và KPSS p=0.1. Xét d=1, D=1, s=12.

Với AirPassengers, sai phân 12 tháng có ADF p=0.01323 và KPSS p=0.072. Xét d=0, D=1 cùng ứng viên d=1, D=1. Chu kỳ 12 tháng phù hợp với chu kỳ năm.

ADF kiểm tra nghiệm đơn vị. KPSS kiểm tra giả thuyết dừng. Đọc ACF/PACF để đề xuất các bậc AR và MA.

## 4. Kết quả dự báo

| Dataset | Mô hình | RMSE | MAE | MAPE (%) |
|---|---|---:|---:|---:|
| a10 | ARIMA(1,1,1) | 4.6243 | 3.6667 | 18.0387 |
| a10 | ARIMA(2,1,1) | 4.6285 | 3.6702 | 18.0551 |
| a10 | SARIMA(1,1,1)x(1,1,1,12) | 2.0023 | 1.5609 | 9.0630 |
| a10 | Log-SARIMA | 1.6768 | 1.3288 | 7.2698 |
| AirPassengers | ARIMA(1,1,1) | 97.4996 | 85.2542 | 21.2913 |
| AirPassengers | SARIMA(1,1,1)x(1,1,1,12) | 30.1418 | 23.5556 | 5.0527 |
| AirPassengers | SARIMA(1,0,1)x(1,1,1,12) | 44.8131 | 38.2442 | 8.3349 |
| AirPassengers | SARIMA(1,0,1)x(1,1,1,12) có intercept | 28.9908 | 22.4982 | 4.8314 |

## 5. Chẩn đoán và giới hạn

Validation trên Train chọn SARIMA cho a10 và SARIMA có intercept cho AirPassengers. Log-SARIMA a10 không đủ điều kiện vì hai fold không hội tụ. Kết quả Test đã được xem ở v14 và mang tính đối chiếu lịch sử.

## 6. Validation và chẩn đoán

| Dataset | RMSE validation của ứng viên được chọn | RMSE validation seasonal naive |
|---|---:|---:|
| a10 | 1.0298 | 1.5077 |
| AirPassengers | 16.6704 | 39.6721 |

Cả hai ứng viên được chọn đều hội tụ khi fit toàn Train và đạt ngưỡng Ljung-Box ở lag 10 và 20. Phần dư AirPassengers vẫn có ACF vượt dải tại lag 23. Validation dùng ba cửa sổ 12 tháng, ngắn hơn khối Test.
