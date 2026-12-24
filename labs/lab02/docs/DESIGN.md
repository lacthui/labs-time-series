# DESIGN — Kiến trúc Lab 2

Biểu đồ ACF/PACF AirPassengers sau sai phân mùa vụ được lưu trong thư mục
plots của từng run. Báo cáo v15 dùng ảnh notebook từ cùng tập Train vì run này
chưa có ảnh riêng. Các run mới đọc ảnh từ chính thư mục run.

Notebook xác định thư mục Lab 2 từ thư mục làm việc. Bảng và tiêu đề mới
hiển thị giới hạn tra bảng của p-value KPSS khi chạm 0.01 hoặc 0.1.

## 1. Luồng và ranh giới module

- **L0 `src/utils/`:** cấu hình, seed, IO, provenance và snapshot môi trường.
- **L1 `src/datasets/loader.py`:** loader cho `a10.csv` và `airline-passengers.csv`; chuẩn hóa schema về `DatetimeIndex` và một `float64` Series; kiểm tra dữ liệu tăng dần, ngày trùng, missing và tần suất; chronological split.
- **L2 `src/models/`:** `stationarity.py` cho ADF/KPSS, sai phân và ACF/PACF; `decomposition.py` cho STL/Classical; `arima_sarima.py` cho ARIMA/SARIMA, forecast metrics và residual diagnostics.
- **L3/L4 `src/evaluation/`:** pipeline chạy từng dataset độc lập, lưu summary và biểu đồ trong cùng run; report đọc summary thay vì hardcode metric.
- **L5:** tests cho loader, split, residual burn-in, Ljung-Box model degrees of freedom, metrics, mỗi dataset và pipeline.

## 2. Data contract và cấu hình

Schema chuẩn sau load: `pd.Series[float64]`, index là `DatetimeIndex` tăng dần, tên series được giữ làm metadata. Dataset key xác định URL/cache, tên cột giá trị, chu kỳ mùa vụ và split. Mỗi dataset có `train_ratio=0.80`, `test_ratio=0.20`; không tạo validation ngẫu nhiên.

Mỗi run lưu một `metrics/summary.json` chứa dataset summaries và model rows gắn dataset key. Mọi forecast phải có index bằng index Test. Run ID là duy nhất và không được ghi đè.

## 3. Hợp đồng mô hình

Validation dùng ba origin mở rộng trong Train, horizon 12 tháng. Mỗi fold fit lại từ đầu và dự báo fixed-origin. Bộ chọn chỉ nhận Train, xếp theo RMSE trung bình của các ứng viên hội tụ đủ fold. Seasonal naive làm đối chứng. Mô hình AirPassengers d=0, D=1 có thêm ứng viên intercept. Kết quả Test được ghi riêng và không tham gia xếp hạng validation.

AirPassengers bổ sung ứng viên SARIMA(1,0,1)x(1,1,1,12) để kiểm tra khả năng dùng riêng sai phân mùa vụ. Bậc được xác định từ chẩn đoán Train và tập ứng viên định trước.

- ARIMA nhận Train, Test và `(p,d,q)`. SARIMA nhận thêm `(P,D,Q,s)`. Fit chỉ trên Train; forecast Test từ origin cuối Train.
- Log-SARIMA fit trên `log(Train)` và inverse forecast về thang gốc trước khi tính metric. Dataset phải dương; nếu không, phép biến đổi log bị từ chối.
- Residual diagnostics cắt các residual khởi động không đáng tin theo bậc sai phân thường và mùa vụ. Ljung-Box nhận `model_df=p+q+P+Q`; chỉ chạy lag lớn hơn `model_df`.
- Cờ `is_white_noise` cho biết cả hai kiểm định Ljung-Box tại lag 10 và 20 đều có `p >= 0.05`. ACF residual được lưu riêng để kiểm tra; cờ này không chứng minh phần dư là white noise. Thiếu một lag cần thiết thì cờ không đạt.
- ADF có H0 unit root; KPSS có H0 stationary. Kết quả được báo bằng p-value thật, giữ dạng khoa học thay vì làm tròn số rất nhỏ thành `0.0`.

## 4. Chống leakage

Split được khóa trước mọi phép chọn tham số và xử lý học từ dữ liệu. ADF/KPSS, IQR, decomposition, ACF/PACF và model fitting dùng Train. Test chỉ dùng sau khi model đã fit để tính forecast metrics. Không forecast một bước có cập nhật observation Test nếu bài lab đang chấm fixed-origin forecast.

## 5. Rủi ro và quyết định

| Rủi ro | Kiểm soát |
|---|---|
| Residual đầu chuỗi chứa initialization effects | Bỏ burn-in theo `d + s*D`, ghi số residual bị loại |
| Ljung-Box thiếu bậc tự do | Dùng `model_df=p+q+P+Q` và xác nhận lag hợp lệ |
| Kết luận white noise dựa riêng lag 10 | Gắn cờ đạt chỉ khi lag 10 và 20 đều đạt |
| Log forecast sai thang đo | Inverse log trước khi tính metric; kiểm tra finite và dương |
| Báo cáo trộn run hoặc dataset | Manifest summary gắn run ID; notebook/report đọc artifact cùng run |
| Decomposition trộn đơn vị cộng/nhân | Vẽ seasonal components theo trục riêng và residual đã quy về cùng thang gốc |

## 6. Artifact và notebook

`src/models/exploration.py` tổng hợp EDA và bảng biến đổi trên Train cho từng dataset. Pipeline lưu kết quả vào summary cùng các biểu đồ EDA và Feature Engineering. Notebook và HTML đọc cùng schema artifact.

Pipeline tạo immutable `outputs/runs/<run_id>/` với config, environment, provenance, metrics và plots. Publication chỉ chọn run ID tường minh. Ba notebook có cell đầu là execution roadmap, gọi module `src/` và hỗ trợ `MODE="view"` / `MODE="train"`.
