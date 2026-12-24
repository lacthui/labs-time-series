# DEFINE — Lab 2: Kiểm định ADF, ARIMA và SARIMA

## 1. Bài toán và mục tiêu

Thực hành nhận diện tính dừng, kiểm định ADF/KPSS, chọn sai phân thường và mùa vụ, đọc ACF/PACF, khớp ARIMA/SARIMA, chẩn đoán residual và đánh giá dự báo theo thời gian.

Lab có hai dataset theo đề gốc:

- **Bài chính:** Monthly Retail Sales (`a10.csv`), chuỗi doanh số bán lẻ dược phẩm theo tháng.
- **Bài nâng cao:** AirPassengers (`airline-passengers.csv`), số hành khách hàng không theo tháng, chu kỳ mùa vụ `s=12`.

## 2. Hợp đồng dữ liệu và đánh giá

- Mỗi dataset là chuỗi đơn biến có cột thời gian và một cột giá trị số. Loader phải sắp xếp thời gian, kiểm tra ngày trùng, giá trị thiếu và tần suất trước khi phân tích.
- Chia riêng từng dataset theo thứ tự thời gian `80% Train / 20% Test`, không shuffle. Chỉ Train được dùng để chọn bậc, kiểm định, decomposition và fit mô hình; Test chỉ mở cho đánh giá forecast.
- Forecast là dự báo nhiều bước từ origin cuối Train cho toàn bộ khối Test. Kết quả và ngày forecast phải khớp từng quan sát Test.
- Metric bắt buộc gồm MAE, RMSE và MAPE (%). MAPE từ chối target bằng 0 và giá trị không hữu hạn.
- Chẩn đoán residual phải bỏ burn-in theo cấu trúc sai phân, tính ACF và Ljung-Box tại lag 10/20 với hiệu chỉnh bậc tự do mô hình. Chỉ kết luận residual phù hợp white noise khi cả hai kiểm định không bác bỏ tự tương quan ở mức 5%.
- Ứng viên gồm ARIMA, SARIMA và Log-SARIMA cho `a10.csv`, cùng các SARIMA mùa vụ cho AirPassengers. Chọn theo validation trên Train và kiểm tra phần dư. Test dùng để đối chiếu dự báo. AIC/BIC chỉ so sánh trực tiếp giữa mô hình có cùng dữ liệu hiệu lực và cùng phép biến đổi.

## 3. Phạm vi và chống rò rỉ

- ADF/KPSS, IQR, decomposition và ACF/PACF chỉ dùng Train.
- Không dùng thống kê Test để xác định outlier, tham số, phép biến đổi hay mô hình.
- Outlier theo IQR là tín hiệu cần điều tra, không tự động bị xóa hoặc winsorize. Lý do giữ/xử lý phải có bằng chứng theo mùa vụ và domain.
- Decomposition additive và multiplicative phải được so sánh trên thang đo phù hợp; không đặt thành phần khác đơn vị trên cùng trục mà không chú giải rõ.
- `AirPassengers` thuộc phạm vi đề gốc; không được ghi N/A hoặc bỏ qua nếu chưa có bằng chứng thực thi. Không tải dữ liệu trực tiếp trong chế độ xem artifact.

## 4. Tiêu chí nghiệm thu

P3 bổ sung validation mở rộng trên Train với ba cửa sổ liên tiếp, mỗi cửa sổ 12 tháng. So sánh các ứng viên định trước cùng seasonal naive theo RMSE, MAE và MAPE. Chỉ ứng viên hội tụ ở cả ba cửa sổ được xếp hạng theo RMSE trung bình. Test đã được xem ở v14 nên kết quả mới trên Test mang tính đối chiếu lịch sử. Với AirPassengers, thêm SARIMA d=0, D=1 có intercept để kiểm tra giả định mức sai phân mùa vụ.

Với AirPassengers, đối chiếu thêm SARIMA(1,0,1)x(1,1,1,12) với ứng viên d=1. Sai phân mùa vụ đơn có thể đủ theo ADF/KPSS trên Train. So sánh holdout để mô tả hiệu quả dự báo của các ứng viên đã định trước.

- EDA cho cả hai dataset chỉ dùng Train. Ghi thống kê phân phối, rolling mean/std 12 tháng, thống kê theo tháng, IQR và decomposition. Thống kê Test chỉ dùng cho đánh giá forecast.
- Feature Engineering so sánh raw, log, sai phân 1, sai phân 12, sai phân kết hợp và các biến đổi log bằng ADF/KPSS, số mẫu và độ lệch chuẩn. ACF/PACF được tính trên Train và dải Bartlett phải căn quanh 0 khi dùng để nhận diện lag.
- Giải thích `d`, `D`, `s` từ bằng chứng trên Train. Các bậc AR/MA là ứng viên cần đối chiếu bằng chẩn đoán và forecast.

- Hai dataset đều có artifact độc lập, split 80/20 theo thời gian và có kiểm tra biên split.
- Các số liệu trong báo cáo khớp artifact của cùng `run_id`; không ghi kết quả chưa chạy.
- ARIMA/SARIMA hội tụ hoặc nêu rõ thất bại; residual burn-in và Ljung-Box dùng đúng bậc tự do; nhãn white-noise khớp cả lag 10 và 20.
- Notebook có roadmap ở cell đầu, gọi hàm từ `src/`, và hỗ trợ `MODE="view"` đọc artifact đã publish cùng `MODE="train"` tái chạy.
- Báo cáo, slide, notebook và README dùng cùng run, metric, kết luận và phạm vi.
- `pytest labs/lab02/tests -q` pass trên code cuối cùng; pipeline reproduce tạo run mới, không ghi đè run cũ.
