# Time-Series Analysis & Forecasting — Labs & Practices

- **Motivation/Background**: Repository này hợp nhất toàn bộ 4 bài thực hành Phân tích và Dự báo Chuỗi Thời Gian (Time-Series) theo kiến trúc **Profile B (Monorepo / Multi-Lab)**. Theo trạng thái đã kiểm tra, khung governance, tài liệu đặc tả (`DESCRIPTION`, `DEFINE`, `DESIGN`, `CONSTRAINTS`, `walkthrough` Section 1), cấu hình L0 và test khung cho cả 4 lab đã được thiết lập; phần mã nguồn mô hình nghiệp vụ và thực nghiệm trên dữ liệu thật là bước triển khai tiếp theo.
- **Purpose**: Tạo điểm vào có căn cứ cho toàn repository, làm rõ lộ trình kiến thức từ thống kê cổ điển đến Machine Learning và Deep Learning đa biến, đồng thời khóa chặt kỷ luật chống rò rỉ dữ liệu (`chronological split`, `fit-on-train`).
- **Overview Pipeline**: Khám phá cấu trúc & chất lượng dữ liệu (Lab 1) -> Kiểm định tính dừng & ARIMA/SARIMA (Lab 2) -> Học có giám sát với Lag/Rolling Features & XGBoost (Lab 3) -> Dự báo đa biến & Walk-forward Backtesting với VAR, XGBoost, LSTM (Lab 4).
- **Last Updated**: 2026-12-13

---

<a id="top"></a>

<div align="center">
  <img src="assets/ts_repository_banner.svg" alt="Time-Series Labs Banner: from statistical decomposition and ARIMA to XGBoost and multivariate LSTM" width="100%" />
  <p><strong>EXPLORATION · STATIONARITY · SUPERVISED ML · MULTIVARIATE DEEP LEARNING</strong></p>
  <p>Phân tích và dự báo chuỗi thời gian có thể tái lập, chống rò rỉ dữ liệu và kiểm chứng bằng bằng chứng thực đo.</p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&amp;logo=python&amp;logoColor=white" alt="Python 3.10+" />
    <img src="https://img.shields.io/badge/Statsmodels-ARIMA%20%7C%20SARIMA-4B8BBE?style=for-the-badge" alt="Statsmodels for ARIMA and SARIMA" />
    <img src="https://img.shields.io/badge/XGBoost-TimeSeriesSplit-189FDD?style=for-the-badge" alt="XGBoost with TimeSeriesSplit" />
    <img src="https://img.shields.io/badge/PyTorch-LSTM%20Multivariate-EE4C2C?style=for-the-badge&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch LSTM" />
    <img src="https://img.shields.io/badge/PyTest-39%20Baseline%20Tests-0A9EDC?style=for-the-badge&amp;logo=pytest&amp;logoColor=white" alt="PyTest suite" />
  </p>
  <p>
    <img src="https://img.shields.io/badge/ARCHITECTURE-Monorepo%204%20Labs-2563EB?style=flat-square" alt="Monorepo 4 Labs" />
    <img src="https://img.shields.io/badge/DATA%20LEAKAGE-Chronological%20%26%20Fit--on--Train-22D3EE?style=flat-square" alt="Anti-leakage policy" />
    <img src="https://img.shields.io/badge/DOCS-Markdown%20%7C%20Mermaid-64748B?style=flat-square&amp;logo=markdown&amp;logoColor=white" alt="Markdown and Mermaid docs" />
  </p>
</div>

> Các thư viện Data/ML/DL được khai báo tại [`requirements.txt`](requirements.txt) (hiện đang comment sẵn nhóm thư viện thực nghiệm để giữ nhẹ môi trường test nền tảng L0). Badge phản ánh định hướng công nghệ của 4 lab, không tuyên bố đã chạy huấn luyện toàn bộ mô hình.

<p align="center">
  <a href="#project-overview">Tổng quan</a> ·
  <a href="#knowledge-map">Bản đồ kiến thức</a> ·
  <a href="#system-architecture">Kiến trúc</a> ·
  <a href="#lab-catalog">Danh mục 4 Labs</a> ·
  <a href="#installation">Cài đặt</a> ·
  <a href="#testing-and-qa">Kiểm thử</a> ·
  <a href="#reproducibility">Tái lập</a> ·
  <a href="#implementation-progress">Tiến độ</a>
</p>

---

## Mục lục

| Nhóm phần | Nhóm phần |
|---|---|
| [00 Danh tính](#repository-identity) · [01 Tổng quan](#project-overview) · [02 Bài toán](#problem-statement) · [03 Mục tiêu](#project-objectives) · [04 Bản đồ kiến thức](#knowledge-map) | [05 Công nghệ](#technology-stack) · [06 Kiến trúc](#system-architecture) · [07 Cấu trúc](#repository-structure) · [08 Danh mục 4 Labs](#lab-catalog) |
| [09 Cài đặt](#installation) · [10 Cách chạy & Kiểm thử](#testing-and-qa) · [11 Quản trị & Tái lập](#reproducibility) | [12 Tiến độ & Giới hạn](#implementation-progress) · [13 Điều hướng tài liệu](#documentation-navigation) |

---

<a id="repository-identity"></a>
## 00 · Danh tính dự án

- **Tên repository:** `labs-time-series` (`https://github.com/lacthui06/labs-time-series.git`)
- **Kiến trúc:** Profile B — Monorepo / Multi-Lab gồm 4 module độc lập (`labs/lab01` đến `labs/lab04`), dùng chung hiến pháp vận hành `.agents/` và playbooks `docs/`.
- **Giới hạn bằng chứng hiện tại:** Cả 4 lab đã có khung Clean Architecture (`L0`–`L4`), cấu hình `default_config.yaml`, bộ tài liệu đặc tả riêng (`DESCRIPTION.md`, `DEFINE.md`, `DESIGN.md`, `CONSTRAINTS.md`, `walkthrough.md` Section 1) và pass bộ test nền tảng. Chưa có code mô hình nghiệp vụ và chưa có log thực nghiệm trên dữ liệu thật.

<a id="project-overview"></a>
## 01 · Tổng quan dự án

Dự báo chuỗi thời gian (Time-Series Forecasting) đòi hỏi sự kết hợp chặt chẽ giữa kiểm định thống kê, kỹ nghệ đặc trưng nhân quả và đánh giá cuốn chiếu theo thời gian thực. Repository tổ chức lộ trình học và triển khai thành 4 bài lab tăng tiến:

1. **Lab 1 (`labs/lab01`):** Khám phá cấu trúc chuỗi thời gian — ACF/PACF, kiểm tra White Noise, phân rã STL/Classical Decomposition, xử lý missing/outliers và trực quan hóa mùa vụ.
2. **Lab 2 (`labs/lab02`):** Kiểm định tính dừng ADF, sai phân thường & mùa vụ, xác định bậc `(p, d, q)` và `(P, D, Q, s)`, xây dựng và chẩn đoán phần dư cho **ARIMA** (`a10.csv`) và **SARIMA** (`airline-passengers.csv`).
3. **Lab 3 (`labs/lab03`):** Chuyển đổi chuỗi thời gian đơn biến (`AEP_hourly.csv`) sang bài toán học có giám sát (Supervised Learning) với lag features & rolling statistics nhân quả, huấn luyện **XGBoost**, **Random Forest**, **Linear Regression**, tối ưu bằng `TimeSeriesSplit` và dự báo multi-step.
4. **Lab 4 (`labs/lab04`):** Dự báo chuỗi thời gian đa biến (**Electricity Load + Weather**: `load`, `temperature`, `humidity`, `wind_speed`, cửa sổ `L=24h`), đối chứng **VAR** (Statistical Baseline), **XGBoost** (ML) và **LSTM** (`LSTM(64)->LSTM(32)->Dense(1)`) qua **Walk-forward Validation**, kèm phần mở rộng Traffic Forecasting (`METR-LA` / `PEMS-BAY`).

<a id="problem-statement"></a>
## 02 · Bài toán & Thách thức Kỹ thuật

- **Tính phụ thuộc thời gian & Phi dừng:** Chuỗi thực tế thường chứa xu hướng (trend) và mùa vụ (seasonality), dễ gây hồi quy giả mạo nếu không kiểm định tính dừng hoặc biến đổi phù hợp.
- **Nguy cơ Rò rỉ Dữ liệu (Data Leakage):** Mọi thao tác xáo trộn ngẫu nhiên (`shuffle`), điền khuyết bằng trung bình toàn cục hoặc `fit` bộ chuẩn hóa trên toàn tập dữ liệu đều làm sai lệch kết quả đánh giá.
- **Đánh giá sát thực tế:** Dự báo 1 lần trên tập tĩnh không phản ánh suy giảm sai số theo thời gian; cần kết hợp `TimeSeriesSplit`, dự báo multi-step và Walk-forward Backtesting.

<a id="project-objectives"></a>
## 03 · Mục tiêu dự án

### Mục tiêu học thuật
- Hiểu bản chất tự tương quan (ACF/PACF), White Noise, phân rã chuỗi và kiểm định nghiệm đơn vị (ADF).
- Nắm vững cách chuyển đổi chuỗi thời gian thành bài toán Supervised Learning và sự khác biệt giữa mô hình thống kê (ARIMA/SARIMA/VAR), cây quyết định (XGBoost/RF) và mạng hồi quy sâu (LSTM).

### Mục tiêu kỹ thuật
- Chuẩn hóa Clean Architecture 5 tầng một chiều (`L0 utils` -> `L1 datasets` -> `L2 models/training` -> `L3 predict` -> `L4 evaluation`) cho từng lab độc lập.
- Khóa chặt nguyên tắc **Chronological Split**, **Causal Features (`shift(k)` với `k >= 1`)**, **Fit-on-Train** và **1-Batch Sanity Overfit Gate** (với LSTM).

<a id="knowledge-map"></a>
## 04 · Bản đồ kiến thức Time-Series

```mermaid
flowchart LR
  TS["Time-Series Labs"] --> L1["Lab 1: Structure & Quality"]
  TS --> L2["Lab 2: Stationarity & Classical"]
  TS --> L3["Lab 3: Univariate Supervised ML"]
  TS --> L4["Lab 4: Multivariate & Backtesting"]

  L1 --> ACF["ACF / PACF (40 lags) & White Noise"]
  L1 --> DEC["STL / Classical Decomposition"]
  L1 --> DQ["Missing (ffill/interp) & Outliers (Z-score/IQR)"]

  L2 --> ADF["ADF Test & Differencing (d, D)"]
  L2 --> ARIMA["ARIMA (a10.csv) & SARIMA (AirPassengers)"]

  L3 --> LAG["Causal Lag & Rolling Features"]
  L3 --> XGB1["XGBoost / RF + TimeSeriesSplit"]

  L4 --> PREP["Chronological 70/15/15 & Fit-on-Train Scaler"]
  L4 --> COMP["VAR vs XGBoost vs LSTM(64->32->1)"]
  L4 --> WF["Walk-forward Validation & Traffic (METR-LA)"]
```

<a id="technology-stack"></a>
## 05 · Công nghệ sử dụng

| Công nghệ | Vai trò trong 4 Labs | Phạm vi |
|---|---|---|
| Python (`>=3.10`) | Ngôn ngữ triển khai chính | Khai báo `Requires-Python: >=3.10` trong `requirements.txt` |
| PyYAML, packaging | Quản lý & validate cấu hình L0 (`AppConfig`) | Đang kích hoạt ở root & cả 4 lab |
| PyTest (`>=8.0`) | Kiểm thử đơn vị, hợp đồng cấu hình & chống rò rỉ | Đang kích hoạt (3 test root + 9 test/lab) |
| NumPy, Pandas | Xử lý mảng, `DatetimeIndex`, lag/rolling features | Dùng cho Lab 1–4 |
| Matplotlib, Seaborn | Trực quan hóa ACF/PACF, decomposition, heatmap, forecast | Dùng cho Lab 1–4 |
| Statsmodels | `adfuller`, `seasonal_decompose`, `STL`, `ARIMA`, `SARIMAX`, `VAR` | Dùng cho Lab 1, 2, 4 |
| Scikit-learn, XGBoost | `StandardScaler`, `TimeSeriesSplit`, `RandomForest`, `XGBRegressor` | Dùng cho Lab 3, 4 |
| PyTorch | Kiến trúc `LSTM(64)->LSTM(32)->Dense(1)` & 1-Batch Sanity Overfit | Dùng cho Lab 4 |

<a id="system-architecture"></a>
## 06 · Kiến trúc hệ thống

Workspace áp dụng mô hình **Shared Governance + Isolated Lab Modules** (không import chéo giữa các lab):

```mermaid
flowchart TB
  ROOT["Root: labs-time-series/"] --> GOV[".agents/ (29 Skills, Checklists, Templates)"]
  ROOT --> DOCS["docs/ (time_series.md, dl_flow.md, dl_data.md)"]
  ROOT --> RTEST["tests/ (Governance & Zero-Emoji Integrity)"]
  ROOT --> LABS["labs/"]

  LABS --> L1["lab01/ (EDA & Data Quality)"]
  LABS --> L2["lab02/ (ADF, ARIMA & SARIMA)"]
  LABS --> L3["lab03/ (XGBoost & TimeSeriesSplit)"]
  LABS --> L4["lab04/ (VAR, XGBoost, LSTM & Walk-forward)"]

  L4 --> L4D["DEFINE / DESIGN / CONSTRAINTS / walkthrough"]
  L4 --> L4C["config/default_config.yaml"]
  L4 --> L4S["src/ (L0 utils -> L1 datasets -> L2 models -> L3 predict -> L4 eval)"]
  L4 --> L4T["tests/ & notebooks/"]
```

<a id="repository-structure"></a>
## 07 · Cấu trúc repository

| Đường dẫn | Vai trò | Điểm vào |
|---|---|---|
| `.agents/` | Hiến pháp vận hành, 29 skills, 4 checklists cổng kiểm tra | [`.agents/AGENTS.md`](.agents/AGENTS.md) |
| `docs/` | Playbook kỹ thuật chuẩn hóa (`time_series.md`, `eda.md`, `dl_*.md`) | [`docs/time_series.md`](docs/time_series.md) |
| `labs/` | 4 bài lab độc lập (`lab01` đến `lab04`) | [`labs/README.md`](labs/README.md) |
| `tests/` | Kiểm thử toàn vẹn governance & chính sách 0 emoji toàn repo | [`tests/test_skeleton_integrity.py`](tests/test_skeleton_integrity.py) |
| `AGENTS.md` | Con trỏ nhanh tới hiến pháp vận hành | [`AGENTS.md`](AGENTS.md) |
| `requirements.txt` | Manifest thư viện dùng chung cho 4 lab | [`requirements.txt`](requirements.txt) |

<a id="lab-catalog"></a>
## 08 · Danh mục 4 Labs

| Lab | Chủ đề & Dataset | Mô hình / Kỹ thuật lõi | Trạng thái hiện tại | Tài liệu Lab |
|---|---|---|---|---|
| **Lab 1** | EDA, ACF/PACF, White Noise, Decomposition & Chất lượng Dữ liệu (`AirPassengers`, Synthetic White Noise) | ACF/PACF 40 lags, STL/Classical, `ffill`/`interpolate`, Z-score/IQR, Heatmap `month x year` | **Spec & Scaffold hoàn tất** (9/9 test khung pass); chưa code nghiệp vụ | [DEFINE](labs/lab01/docs/DEFINE.md) · [DESIGN](labs/lab01/docs/DESIGN.md) · [walkthrough](labs/lab01/docs/walkthrough.md) |
| **Lab 2** | Kiểm định ADF & ARIMA/SARIMA (`a10.csv`, `airline-passengers.csv`) | ADF Test, sai phân `(d=1, D=1)`, `ARIMA`, `SARIMA(s=12)`, Residual Diagnostics, MAE/RMSE/MAPE | **Spec & Scaffold hoàn tất** (9/9 test khung pass); chưa code nghiệp vụ | [DEFINE](labs/lab02/docs/DEFINE.md) · [DESIGN](labs/lab02/docs/DESIGN.md) · [walkthrough](labs/lab02/docs/walkthrough.md) |
| **Lab 3** | Dự báo đơn biến bằng ML (`AEP_hourly.csv`) | Lag features, Rolling mean/std nhân quả, Linear Regression, Random Forest, XGBoost, `TimeSeriesSplit`, Multi-step | **Spec & Scaffold hoàn tất** (9/9 test khung pass); chưa code nghiệp vụ | [DEFINE](labs/lab03/docs/DEFINE.md) · [DESIGN](labs/lab03/docs/DESIGN.md) · [walkthrough](labs/lab03/docs/walkthrough.md) |
| **Lab 4** | Dự báo đa biến (`Electricity Load + Weather`, nâng cao `METR-LA`/`PEMS-BAY`) | Chronological `70/15/15`, `StandardScaler` fit-on-train, `VAR` vs `XGBoost` vs `LSTM(64->32->1)`, Walk-forward | **Spec & Scaffold hoàn tất** (9/9 test khung pass); chưa code nghiệp vụ | [DEFINE](labs/lab04/docs/DEFINE.md) · [DESIGN](labs/lab04/docs/DESIGN.md) · [walkthrough](labs/lab04/docs/walkthrough.md) |

<a id="installation"></a>
## 09 · Cài đặt môi trường

Chạy từ thư mục gốc repository:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Khi bắt đầu triển khai code thực nghiệm cho Lab 1–4, bỏ comment nhóm thư viện Data/ML/DL trong [`requirements.txt`](requirements.txt) (`numpy`, `pandas`, `matplotlib`, `seaborn`, `statsmodels`, `scikit-learn`, `xgboost`, `torch`) trước khi chạy `pip install -r requirements.txt`.

<a id="testing-and-qa"></a>
## 10 · Cách chạy & Kiểm thử

```powershell
# 1. Kiểm tra toàn vẹn governance, 29 skills & chính sách 0 emoji ở gốc
pytest tests/ -q

# 2. Kiểm tra cấu hình L0 và test suite độc lập của từng lab
pytest labs/lab01/tests/ -q
pytest labs/lab02/tests/ -q
pytest labs/lab03/tests/ -q
pytest labs/lab04/tests/ -q
```

**Kết quả kiểm chứng thực tế trên checkout hiện tại:**
- `pytest tests/ -q`: **3 passed**
- `pytest labs/lab01/tests/ -q`: **9 passed**
- `pytest labs/lab02/tests/ -q`: **9 passed**
- `pytest labs/lab03/tests/ -q`: **9 passed**
- `pytest labs/lab04/tests/ -q`: **9 passed**

<a id="reproducibility"></a>
## 11 · Quản trị, Chống Rò rỉ & Tái lập

- **Chronological Split:** Cấm `shuffle` ở mọi lab; thứ tự thời gian được khóa theo chỉ số thời gian tăng dần (Lab 2–3: 80/20 cho bài toán hoặc 70/10/20 trong config L0; Lab 4: 70/15/15).
- **Fit-on-Train:** `StandardScaler`, `SimpleImputer` và các phép biến đổi thống kê chỉ `fit` trên tập Train.
- **Seed & Provenance:** Cố định seed (`seed = 42`) qua `src/utils/seed.py`; mỗi lần chạy lưu cấu hình và metadata vào `outputs/runs/<run_id>/` (git-ignored).
- **Văn bản sạch:** Tuân thủ nghiêm ngặt chính sách **0 emoji/icon** trong mã nguồn, log, tài liệu markdown và notebook.

<a id="implementation-progress"></a>
## 12 · Tiến độ & Giới hạn hiện tại

| Giai đoạn | Trạng thái | Ghi chú |
|---|---|---|
| M0 — Monorepo Refactor & Spec Setup | **Hoàn tất** | Cấu trúc 4 lab, tài liệu `DESCRIPTION`/`DEFINE`/`DESIGN`/`CONSTRAINTS`/`walkthrough` Section 1 và 39/39 test khung pass |
| M1 — Triển khai Lab 1 (`lab01`) | **Chưa bắt đầu** | Cần breakdown & viết code `src/datasets/`, `src/models/`, `src/evaluation/` + tests cho 6 bài tập |
| M2 — Triển khai Lab 2 (`lab02`) | **Chưa bắt đầu** | Cần tải `a10.csv` & `airline-passengers.csv`, viết ADF/ARIMA/SARIMA + tests |
| M3 — Triển khai Lab 3 (`lab03`) | **Chưa bắt đầu** | Cần nạp `AEP_hourly.csv`, viết lag/rolling nhân quả, XGBoost/RF + `TimeSeriesSplit` |
| M4 — Triển khai Lab 4 (`lab04`) | **Chưa bắt đầu** | Cần nạp Electricity Load + Weather, viết VAR/XGBoost/LSTM, 1-batch sanity check & Walk-forward |

<a id="documentation-navigation"></a>
## 13 · Điều hướng tài liệu nhanh

- **Playbook Time-Series chuẩn:** [`docs/time_series.md`](docs/time_series.md)
- **Hiến pháp & 29 Skills:** [`.agents/AGENTS.md`](.agents/AGENTS.md) · [`.agents/skills/INDEX.md`](.agents/skills/INDEX.md)
- **Tài liệu từng Lab:**
  - Lab 1: [`DESCRIPTION.md`](labs/lab01/docs/DESCRIPTION.md) · [`DEFINE.md`](labs/lab01/docs/DEFINE.md) · [`DESIGN.md`](labs/lab01/docs/DESIGN.md) · [`walkthrough.md`](labs/lab01/docs/walkthrough.md)
  - Lab 2: [`DESCRIPTION.md`](labs/lab02/docs/DESCRIPTION.md) · [`DEFINE.md`](labs/lab02/docs/DEFINE.md) · [`DESIGN.md`](labs/lab02/docs/DESIGN.md) · [`walkthrough.md`](labs/lab02/docs/walkthrough.md)
  - Lab 3: [`DESCRIPTION.md`](labs/lab03/docs/DESCRIPTION.md) · [`DEFINE.md`](labs/lab03/docs/DEFINE.md) · [`DESIGN.md`](labs/lab03/docs/DESIGN.md) · [`walkthrough.md`](labs/lab03/docs/walkthrough.md)
  - Lab 4: [`DESCRIPTION.md`](labs/lab04/docs/DESCRIPTION.md) · [`DEFINE.md`](labs/lab04/docs/DEFINE.md) · [`DESIGN.md`](labs/lab04/docs/DESIGN.md) · [`walkthrough.md`](labs/lab04/docs/walkthrough.md)
