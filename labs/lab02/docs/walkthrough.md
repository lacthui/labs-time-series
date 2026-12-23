# Walkthrough — Lab 2: Kiểm định ADF & Mô hình ARIMA / SARIMA

## Section 1: Spec & Baseline Setup

### 1.0. Tóm tắt Cách hiểu Đề & Hợp đồng Dữ liệu
- **Dataset duy nhất:** Monthly Retail Sales (`a10.csv` — doanh số bán lẻ hàng tháng theo chuỗi thời gian đơn biến).
- **Mục tiêu:** Đánh giá tính dừng bằng kiểm định **ADF** kết hợp **KPSS**, xác định bậc sai phân `d`, dùng **ACF/PACF** trên chuỗi dừng để chọn cặp `(p, q)`, huấn luyện các mô hình `ARIMA(p, d, q)` (và đối chứng `SARIMA` với `s=12` trên chính `a10.csv`), chẩn đoán phần dư và đánh giá dự báo trên tập Test 20%.
- **Hợp đồng Anti-Leakage:** Chia tập theo đúng thứ tự thời gian `Train (80%)` / `Test (20%)`, tuyệt đối không shuffle; mọi bước chọn tham số `(p, q)`, phân rã, kiểm tra IQR và fit mô hình chỉ thực hiện trên tập `Train`.
- **Waiver split:** `docs/time_series.md` gợi ý mặc định `70/15/15`; đề Lab 2 yêu cầu `80/20` nên Lab 2 dùng `80/20` theo đề và ghi waiver trong `DEFINE.md`.
- **Phạm vi `docs/time_series.md`:** Các bước không áp dụng cho ARIMA đơn biến theo tháng (day-of-week, volatility clustering, sin/cos, train-only scaling, lag/rolling feature table, 3D window, multi-step H=5, feature selection) được ghi N/A trong `DEFINE.md`.

### 1.1. Mô hình Baseline & Ngưỡng Chấp nhận
- **Baseline 1:** `ARIMA(1, 1, 1)` trên `Train (80%)`.
- **Ứng viên đối chứng:** `ARIMA(2, 1, 1)` và `SARIMA(1, 1, 1)x(1, 1, 1, 12)` (khai thác thêm chu kỳ mùa vụ 12 tháng của doanh số bán lẻ).
- **Ngưỡng nghiệm thu:**
  - Chuỗi sau sai phân đạt tính dừng (`ADF p-value < 0.05` và `KPSS p-value >= 0.05`).
  - Mô hình hội tụ (`converged = True`), ghi đầy đủ `AIC`, `BIC`, `MAE`, `RMSE`, `MAPE (%)` từ run thực tế.
  - Mọi unit test trong `labs/lab02/tests/` pass 100%, văn bản sạch không emoji.

---

## Section 2: Methods & Experiment Changelog (run `lab02_v5`)

### 2.1. Dữ liệu & Chia tập (`src/datasets/loader.py`, `src/evaluation/pipeline.py`)
- `a10.csv`: `204` quan sát theo tháng (`1991-07-01` đến `2008-06-01`), `missing = 0`, `mean = 10.6944`, `std = 5.957`, `min = 2.8145`, `max = 29.6654`.
- Chia chronological đọc từ config (`data.train_ratio = 0.80`, `data.val_ratio = 0.0`, `data.test_ratio = 0.20`, không shuffle):
  - `Train = 163` (`1991-07-01` đến `2005-01-01`).
  - `Test = 41` (`2005-02-01` đến `2008-06-01`).

### 2.2. Kiểm tra Outlier IQR trên Train (`detect_iqr_outliers`, `docs/time_series.md` Bước 2)
- Ngưỡng IQR `k = 1.5`: `Q1 = 5.2596`, `Q3 = 11.1471`, `IQR = 5.8875`, biên dưới `-3.5716`, biên trên `19.9783`.
- Phát hiện `1` điểm vượt biên: `2005-01-01` với giá trị `20.7787`.
- Xử lý: `kept_raw` — điểm này là đỉnh mùa vụ thật ở tháng 1 cuối chuỗi Train; cắt biên hoặc `ffill` sẽ làm lệch mức cuối chuỗi mà ARIMA/SARIMA dùng để dự báo, nên giữ nguyên và không xóa dòng.

### 2.3. So sánh Phân rã STL vs Classical (`src/models/decomposition.py`, `docs/time_series.md` Bước 3)
Chạy trên Train, chu kỳ `s = 12`, `151` điểm căn chỉnh:

| Phương pháp | Residual Std | Residual MAE | Residual ACF(1) | Residual ACF(12) |
| :--- | :--- | :--- | :--- | :--- |
| `STL (robust=True)` | **0.4020** | **0.2340** | -0.0798 | **0.1686** |
| `Classical Multiplicative` | 0.4152 | 0.2947 | -0.1676 | 0.3677 |
| `Classical Additive` | 0.5464 | 0.4178 | -0.1315 | 0.5759 |

Kết luận: `STL (robust=True)` có residual std/MAE thấp hơn và ACF(12) thấp hơn rõ so với Classical Multiplicative; phù hợp với dữ liệu có biên độ mùa vụ phình theo xu hướng.

### 2.4. Kiểm định ADF & KPSS (`src/models/stationarity.py`)
| Chuỗi (Train) | ADF stat | ADF p-value | KPSS stat | KPSS p-value | Kết luận |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `train_raw` | 2.2309 | 0.998907 | 1.8801 | 0.0100 | Không dừng |
| `train_diff1` (`d=1`) | -1.7061 | 0.427986 | 0.2847 | 0.1000 | ADF chưa dừng do còn mùa vụ `s=12` |
| `log_diff1` (`ln(y)` + `d=1`) | -3.6595 | 0.004720 | 0.1102 | 0.1000 | Dừng theo ADF + KPSS |
| `train_diff1_seasonal12` (`d=1, D=1, s=12`) | -8.7879 | 2.28e-14 | 0.0384 | 0.1000 | Dừng mạnh |

### 2.5. ACF/PACF với Dải phẳng White Noise và Dải Bartlett (`compute_acf_pacf_values`)
- Sau `d=1` (`n = 162`, dải phẳng `+/-0.154`):
  - `sig_acf_lags` (dải phẳng): `[1, 11, 12, 13, 23, 24, 25, 35, 36]`.
  - `sig_acf_bartlett_lags` (dải Bartlett): `[1, 10, 11, 13, 23, 25, 35]`; dải Bartlett tại lag 12 là `[0.6510, 1.0192]` nên gai mùa vụ tại lag 12 không vượt dải phễu.
  - `sig_pacf_lags` (dải phẳng): `[1, 2, 10, 11, 12, 13, 15]`.
- Sau `d=1, D=1, s=12` (`n = 150`, dải phẳng `+/-0.160`):
  - `sig_acf_lags`: `[1, 3, 4, 7, 23, 24, 26, 27]`.
  - `sig_acf_bartlett_lags`: `[1, 4, 7, 22, 24, 27, 30, 33]`.
  - `sig_pacf_lags`: `[1, 2, 4, 5, 25, 36]`.
- Cách dùng: dải phẳng dùng kiểm định White Noise trên chuỗi/residual; dải Bartlett dùng khi xác định bậc cắt cụt `q` của `MA(q)`.

### 2.6. Tái lập & Artifact
- Pipeline chạy bằng `python scripts/reproduce_results.py --run-id lab02_v5` (ghi vào `outputs/runs/lab02_v5/`).
- Publish bằng `python scripts/publish_artifacts.py` theo `config/publication.json` (`selected_runs.lab02 = lab02_v5`) ra `outputs/published/lab02/` (19 file bằng chứng).
- Sinh báo cáo HTML bằng `python scripts/generate_html_report.py`.
- 3 notebook (`01_eda.ipynb`, `02_feature_engineering.ipynb`, `03_modeling.ipynb`) đã chạy lại trên artifact v5.
- Kiểm thử: `pytest labs/lab02/tests -q` pass `15/15`.

---

## Section 3: Results, Diagnostics & Final Technical Report

### 3.1. Bảng So sánh Kết quả Thực nghiệm (`outputs/published/lab02/metrics/summary.json`, run `lab02_v5`)

| Mô hình | AIC | BIC | Converged | MAE | RMSE | MAPE (%) | Ljung-Box p (Lag 10 / 20) | Max Error (Date) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ARIMA(1, 1, 1)` | 582.47 | 591.73 | True | 3.6667 | 4.6243 | 18.0387% | 0.3857 / 0.0000 | 12.1266 (`2008-01-01`) |
| `ARIMA(2, 1, 1)` | 584.46 | 596.81 | True | 3.6702 | 4.6285 | 18.0551% | 0.3833 / 0.0000 | 12.1328 (`2008-01-01`) |
| `SARIMA(1, 1, 1)x(1, 1, 1, 12)` | **231.11** | **245.67** | True | **1.5024** | **1.9453** | **8.6948%** | 0.0712 / **0.4924** | **4.0543** (`2006-02-01`) |

### 3.2. Chẩn đoán & Kết luận
- Giữa 2 ứng viên ARIMA thuần, `ARIMA(1,1,1)` tối ưu hơn `ARIMA(2,1,1)` vì `AIC/BIC` thấp hơn và sai số ngang nhau. Tuy nhiên, phần dư của cả hai vẫn còn tự tương quan ở lag mùa vụ (`lb_lag_20_pval = 0.0`), dẫn đến hụt đỉnh tháng 1 (`max_abs_error = 12.13`).
- Khi bổ sung thành phần mùa vụ `s=12` bằng `SARIMA(1,1,1)x(1,1,1,12)`, `RMSE` giảm hơn một nửa (từ `4.6243` xuống `1.9453`), `MAPE` giảm từ `18.04%` xuống `8.69%`, và phần dư đạt White Noise (`lb_lag_20_pval = 0.4924 > 0.05`).
- **Lưu ý AIC:** `AIC = 231.11` của SARIMA và `AIC = 582.47` của ARIMA không so trực tiếp được vì khác bậc sai phân và số mẫu hiệu lực; tiêu chí quyết định là MAE/RMSE/MAPE trên Test (cùng tập 41 tháng) và chẩn đoán phần dư.
- **Kết luận:** `SARIMA(1,1,1)x(1,1,1,12)` là mô hình cuối cho `a10.csv` trong phạm vi Lab 2; phần dư đạt White Noise, dự báo bám mùa vụ 12 tháng tốt hơn ARIMA thuần.
