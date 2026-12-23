# Slide Trình Bày — Lab 2: Kiểm định ADF, ARIMA & SARIMA (`a10.csv`)

> **Người thực hiện:** Time-Series Lab Team | **Ngày báo cáo:** 2026-12-23
> **Run thật:** `lab02_v5` | **Nguồn số liệu:** `outputs/published/lab02/metrics/summary.json`

---

<!-- slide -->
## Slide 1: Bìa Báo Cáo
- **Tiêu đề:** Lab 2 — Kiểm định tính dừng & dự báo ARIMA / SARIMA trên Monthly Retail Sales.
- **Dataset:** `a10.csv` (204 tháng, 1991-07 đến 2008-06).
- **Mô hình chính:** `ARIMA(1,1,1)`, `ARIMA(2,1,1)`, `SARIMA(1,1,1)x(1,1,1,12)`.
- **Stack:** Python, pandas, statsmodels, matplotlib.

> **Presenter Notes:** Giới thiệu mục tiêu: kiểm định dừng, chọn bậc mô hình, chẩn đoán phần dư và đánh giá trên tập Test.

---

<!-- slide -->
## Slide 2: Bối Cảnh & Mục Tiêu
- Doanh số bán lẻ theo tháng có xu hướng tăng và mùa vụ 12 tháng rõ rệt.
- Dùng trực tiếp chuỗi không dừng vào ARIMA dễ gây hồi quy giả mạo.
- Mục tiêu: xác định `d`, `(p, q)`, `(P, D, Q, s)` bằng bằng chứng thống kê và đánh giá dự báo trên 20% cuối chuỗi.

> **Presenter Notes:** Nêu 3 câu hỏi: chuỗi có dừng không, chọn mô hình nào, mô hình dự báo tốt đến đâu.

---

<!-- slide -->
## Slide 3: Phạm Vi & Dữ Liệu
- **Dataset:** Monthly Retail Sales (`a10.csv`), 1 biến `value`, tần suất tháng.
- **Dữ liệu:** 204 quan sát, `missing = 0`, `mean = 10.6944`, `std = 5.957`.
- **Trong phạm vi:** ADF + KPSS, log transform, sai phân, STL vs Classical, ACF/PACF, ARIMA/SARIMA, residual diagnostics.
- **Ngoài phạm vi / N/A:** day-of-week, volatility clustering, sin/cos, scaling, feature lag/rolling, 3D window, multi-step H=5.
- **Waiver split:** đề Lab 2 yêu cầu `80/20`; `docs/time_series.md` mặc định `70/15/15` -> áp dụng `80/20` theo đề.

> **Presenter Notes:** Nhấn mạnh lý do có waiver và các bước không áp dụng cho dữ liệu tháng đơn biến.

---

<!-- slide -->
## Slide 4: Hợp Đồng Dữ Liệu & Chống Rò Rỉ
- **Split chronological không shuffle:** Test là 41 tháng cuối, Train là 163 tháng đầu.
- **Mốc khóa:** `train_end = 2005-01-01`, `test_start = 2005-02-01`.
- **Nguyên tắc:** mọi chọn tham số, phân rã, kiểm tra IQR và fit mô hình chỉ trên Train.
- **Test:** chỉ dùng để tính MAE, RMSE, MAPE sau khi fit xong.

> **Presenter Notes:** Giải thích vì sao không được shuffle dữ liệu chuỗi thời gian.

---

<!-- slide -->
## Slide 5: Chất Lượng Dữ Liệu (IQR & Missing)
- `missing_count = 0` -> không cần `ffill`/`bfill`/`interpolate`.
- Kiểm tra IQR trên Train: `Q1 = 5.2596`, `Q3 = 11.1471`, `IQR = 5.8875`, biên trên `19.9783`.
- Phát hiện `1` điểm: `2005-01-01`, giá trị `20.7787`.
- Xử lý: `kept_raw` — là đỉnh mùa vụ thật ở cuối Train, cắt/ffill sẽ làm lệch mức cuối chuỗi dùng cho dự báo.

> **Presenter Notes:** Trình bày quyết định không sửa outlier và lý do kỹ thuật.

---

<!-- slide -->
## Slide 6: Kiến Trúc Hệ Thống (L0-L5)
- `L0 Utils`: config, seed, IO, provenance.
- `L1 Datasets`: loader `a10.csv`, split theo config, `detect_iqr_outliers`.
- `L2 Models`: `stationarity.py` (ADF, KPSS, log, differencing, ACF/PACF + Bartlett), `decomposition.py` (STL vs Classical), `arima_sarima.py`.
- `L3 Evaluation`: `plots.py` (15 biểu đồ), `pipeline.py` (end-to-end).
- `L4 Presentation`: 3 notebook, `reproduce_results.py`, `publish_artifacts.py`, HTML report.
- `L5 Quality Gate`: 15 unit/integration tests.

> **Presenter Notes:** Nhấn mạnh pipeline đọc split ratio từ config và chạy tái lập bằng một lệnh.

---

<!-- slide -->
## Slide 7: Kiểm Định Dừng, Phân Rã & ACF/PACF
- **ADF + KPSS:**
  - `train_raw`: ADF `2.2309` (`p = 0.998907`), KPSS `1.8801` (`p = 0.01`) -> không dừng.
  - `d=1`: ADF `-1.7061` (`p = 0.427986`) -> chưa dừng do mùa vụ.
  - `log_diff1`: ADF `-3.6595` (`p = 0.00472`), KPSS `p = 0.10` -> dừng.
  - `d=1, D=1, s=12`: ADF `-8.7879` (`p = 2.28e-14`), KPSS `p = 0.10` -> dừng mạnh.
- **STL vs Classical:** STL `resid_std = 0.4020`, `ACF12 = 0.1686`; Classical Multiplicative `resid_std = 0.4152`, `ACF12 = 0.3677` -> STL lọc mùa vụ tốt hơn.
- **ACF/PACF:** dùng dải phẳng cho White Noise, dải Bartlett cho xác định `q` của MA(q).

> **Presenter Notes:** Chỉ rõ vì sao thêm sai phân mùa vụ thay vì tăng `d=2`.

---

<!-- slide -->
## Slide 8: Kết Quả Mô Hình Trên Test 20%
| Mô hình | AIC | BIC | MAE | RMSE | MAPE (%) | Ljung-Box p (10/20) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ARIMA(1,1,1)` | 582.47 | 591.73 | 3.6667 | 4.6243 | 18.0387 | 0.3857 / 0.0000 |
| `ARIMA(2,1,1)` | 584.46 | 596.81 | 3.6702 | 4.6285 | 18.0551 | 0.3833 / 0.0000 |
| `SARIMA(1,1,1)x(1,1,1,12)` | 231.11 | 245.67 | **1.5024** | **1.9453** | **8.6948** | 0.0712 / **0.4924** |

- `SARIMA` giảm RMSE hơn một nửa so với `ARIMA(1,1,1)` và phần dư đạt White Noise ở lag 20.
- AIC giữa ARIMA và SARIMA khác bậc sai phân/số mẫu nên không so trực tiếp; ưu tiên MAE/RMSE/MAPE trên cùng tập Test.

> **Presenter Notes:** Nhấn mạnh chẩn đoán phần dư và sai số thực tế trên Test.

---

<!-- slide -->
## Slide 9: Hạn Chế & Bài Học
- Chỉ 1 dataset đơn biến theo tháng; chưa có tập Validation riêng hay rolling backtest nhiều fold.
- Outlier IQR duy nhất nằm ở đỉnh mùa vụ cuối Train; nếu cắt biên sẽ làm lệch mức dự báo.
- Phần dư `SARIMA` đạt White Noise ở lag 20 nhưng lag 10 p = `0.0712` còn sát ngưỡng 0.05 -> cần theo dõi nếu mở rộng horizon.
- Chưa áp dụng các đặc trưng ngoại sinh (sin/cos, văn bản, khuyến mãi) vì nằm ngoài phạm vi ARIMA đơn biến.

> **Presenter Notes:** Nêu giới hạn một cách thẳng thắn, tránh khẳng định quá mức.

---

<!-- slide -->
## Slide 10: Kết Luận & Hỏi Đáp
- `a10.csv` không dừng ở chuỗi gốc; cần `d=1` và sai phân mùa vụ `D=1, s=12` để đạt dừng.
- `SARIMA(1,1,1)x(1,1,1,12)` là mô hình tốt nhất trong 3 ứng viên trên Test 20% (`RMSE = 1.9453`, `MAPE = 8.69%`).
- Quy trình đã tái lập bằng `scripts/reproduce_results.py`, publish run `lab02_v5`, 15/15 test pass.
- **Câu hỏi thảo luận:** Khi nào nên tăng `d` lên 2? Vì sao dùng dải Bartlett? Xử lý outlier mùa vụ thế nào cho đúng?

> **Presenter Notes:** Mời lớp đặt câu hỏi; tham chiếu `viva_qa.md` cho các câu phản biện sâu.
