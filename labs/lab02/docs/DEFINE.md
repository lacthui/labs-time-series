# DEFINE — Lab 2: Kiểm định ADF & Mô hình ARIMA / SARIMA

## 1. Bài toán & Mục tiêu
Thực hành quy trình chuẩn phân tích tính dừng, kiểm định Augmented Dickey-Fuller (ADF) kết hợp KPSS, xác định tham số sai phân `d` và cặp tham số `(p, d, q)` từ ACF/PACF để xây dựng, chẩn đoán phần dư và đánh giá mô hình dự báo chuỗi thời gian `ARIMA` (và đối chứng `SARIMA` với mùa vụ `s=12`) trên **1 dataset duy nhất: Monthly Retail Sales (`a10.csv`)**.

## 2. Hợp đồng Dữ liệu Đầu vào / Đầu ra (Input / Output Contract)
- **Dataset:** Monthly Retail Sales (`a10.csv`, nguồn `selva86/datasets`, doanh số bán lẻ dược phẩm theo tháng tại Úc).
- **Input:** Chuỗi đơn biến theo tháng (`date` -> `DatetimeIndex`, `value` -> `float64`), `204` quan sát (`1991-07-01` đến `2008-06-01`), `missing_count = 0`.
- **Chia tập (Anti-Leakage):** Chronological split `80% Train` / `20% Test`, tuyệt đối không shuffle.
  - Cấu hình: `data.train_ratio = 0.80`, `data.val_ratio = 0.0`, `data.test_ratio = 0.20`, `split_strategy = chronological`.
  - **Waiver so với `docs/time_series.md`:** Playbook gợi ý mặc định `70/15/15`; đề Lab 2 yêu cầu `80/20` và không có tập Validation riêng. Lab 2 áp dụng `80/20` theo đề bài và ghi waiver này thay vì thêm tập Validation ngoài phạm vi bài lab.
  - **Mốc khóa (Lock Boundaries):** `train_end = 2005-01-01`, `test_start = 2005-02-01`; toàn bộ tham số mô hình chỉ fit trên Train.
- **Output bắt buộc (run thật `lab02_v5`):**
  1. Bảng thống kê EDA, kiểm tra outlier IQR trên Train và kiểm định ADF + KPSS (chuỗi gốc, sau sai phân bậc 1 `d=1`, sau `log` + sai phân bậc 1, sau sai phân thường + mùa vụ `d=1, D=1, s=12`).
  2. So sánh phân rã `STL (robust=True)` với `Classical Multiplicative/Additive` trên Train (residual std/MAE, ACF lag 1 và lag 12).
  3. Biểu đồ ACF/PACF chuỗi dừng kèm dải phẳng White Noise (`+/- 1.96/sqrt(N)`) và dải Bartlett (dải phễu) cho ACF, lập luận chọn `(p, d, q)`.
  4. Bảng so sánh 2 ứng viên `ARIMA` theo `AIC`, `BIC`, trạng thái hội tụ (`converged`), chẩn đoán phần dư (`mean`, `std`, `Ljung-Box p-value` lag 10/20, ACF residuals) và dự báo trên tập Test 20% (`MAE`, `RMSE`, `MAPE (%)`).
  5. Đối chứng thêm `SARIMA(p, d, q)x(P, D, Q, 12)` trên chính `a10.csv`.
  6. 3 notebook (`01_eda.ipynb`, `02_feature_engineering.ipynb`, `03_modeling.ipynb`), script tái lập `scripts/reproduce_results.py`, báo cáo `report/index.html`, slide `report/presentation.md`, và bộ vấn đáp `viva_qa.md`.

## 3. Đối chiếu Phạm vi với `docs/time_series.md`
| Bước trong `docs/time_series.md` | Trạng thái ở Lab 2 | Ghi chú |
| :--- | :--- | :--- |
| Chia split theo thời gian | Áp dụng có waiver | `80/20` theo đề Lab 2; khóa mốc Train/Test; không shuffle |
| Rolling mean/std | Áp dụng một phần | Rolling 12 tháng (tương đương chu kỳ mùa vụ tháng) trong `01_a10_overview.png` |
| ADF + KPSS | Áp dụng đầy đủ | Chạy đồng thời trên 4 chuỗi Train (raw, `d=1`, `log_diff1`, `d=1,D=1,s=12`) |
| Log Return / sai phân bậc 1 / sai phân mùa vụ | Áp dụng đầy đủ | `ln(y)` + `diff()`, `diff()`, `diff(12)` |
| Phân rã STL vs Classical | Áp dụng đầy đủ | So sánh trên Train, lưu `01f_a10_stl_vs_classical.png` |
| ACF/PACF dải phẳng White Noise vs dải Bartlett | Áp dụng đầy đủ | ACF hiển thị cả hai dải; residual kiểm tra bằng dải phẳng + Ljung-Box |
| Calendar effects (day-of-week, monthly boxplot/seasonal/heatmap) | Áp dụng phần tháng; N/A phần weekday | Dữ liệu theo tháng nên không có day-of-week; có Seasonal Plot + Heatmap tháng x năm |
| Volatility clustering (ARCH/GARCH) | N/A | Chuỗi doanh số bán lẻ theo tháng, không phải lợi suất tài chính tần suất cao |
| Xử lý missing values (`ffill`/`bfill`/`interpolate`) | N/A | `a10.csv` có `missing_count = 0`; đã kiểm chứng và ghi nhận, không cần nội suy |
| Xử lý outlier & IQR-first | Áp dụng kiểm tra | Phát hiện `1` điểm vượt IQR trên Train (`2005-01-01`, `20.7787`); xử lý `kept_raw` do là đỉnh mùa vụ thật ở cuối chuỗi |
| Cyclical Sin/Cos encoding | N/A | Lab 2 mô hình hóa ARIMA/SARIMA đơn biến, không dùng đặc trưng ngoại sinh |
| Train-only scaling | N/A | ARIMA/SARIMA không phụ thuộc thang đo; log transform là phép biến đổi điểm, không fit tham số |
| Lag/rolling features, chỉ báo kỹ thuật | N/A | Thành phần AR/MA/mùa vụ của ARIMA/SARIMA thay thế bảng đặc trưng thủ công |
| Feature selection, 3D windowing, multi-step H=5 | N/A | Không thuộc phạm vi mô hình thống kê đơn biến của Lab 2 |
| Inverse scaling | N/A | Mô hình dự báo trực tiếp trên thang gốc (`value`) |

## 4. Tiêu chí Nghiệm thu (Acceptance Criteria)
- `pytest labs/lab02/tests -q` pass `15/15`.
- Mọi chỉ số (`ADF`, `KPSS`, `AIC`, `BIC`, `MAE`, `RMSE`, `MAPE`, decomposition, IQR) trích xuất từ run thật `lab02_v5` trong `outputs/runs/lab02_v5/` và publish tại `outputs/published/lab02/`.
- 3 notebook, `report/index.html`, `report/presentation.md` và `viva_qa.md` hiển thị đầy đủ số liệu, biểu đồ tiếng Việt và trả lời câu hỏi.
- Script `scripts/reproduce_results.py` chạy lại được pipeline từ code.
