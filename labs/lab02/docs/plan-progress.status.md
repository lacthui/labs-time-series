# Tiến độ Lab 2

Run đang publish là `lab02_v15`. Phạm vi gồm a10 và AirPassengers.

## P0 và P1

- [x] Khóa split theo thời gian 80/20 cho từng dataset.
- [x] Fit và kiểm định trên Train. Dự báo toàn bộ Test từ cuối Train.
- [x] Hiệu chỉnh burn-in, bậc tự do Ljung-Box và cờ đánh giá ở lag 10 và 20.

## P2

- [x] P2.1 — EDA trên Train của hai dataset gồm rolling 12 tháng, phân phối, thống kê theo tháng, IQR và phân rã.
- [x] P2.2 — So sánh tám phép biến đổi bằng ADF/KPSS, số mẫu, độ lệch chuẩn và ACF/PACF. Giải thích lựa chọn d, D, s.
- [x] P2.3 — Chạy `python -m pytest labs/lab02/tests -q` từ gốc workspace, đạt 18 test. Chạy pipeline thật tạo `lab02_v14`.
- [x] P2.4 — Publish run v14, sinh HTML và chạy lại ba notebook. Cập nhật walkthrough từ cùng artifact.

## P3

- [x] Validation mở rộng ba fold trên Train, horizon 12 tháng, đối chứng seasonal naive.
- [x] Thêm ứng viên AirPassengers d=0, D=1 có intercept. Chỉ xếp ứng viên hội tụ đủ fold.
- [x] Chạy `lab02_v15`, ghi dự báo fixed-origin, phần dư và kết quả đối chiếu Test.
- [x] Đồng bộ publication, HTML theo mẫu gốc, walkthrough và notebook.

## P4 — Tinh chỉnh HTML theo DESCRIPTION.md, Đối chứng d=2 & Prompting Log

- [x] P4.1 — Sửa lỗi Matplotlib headless backend (`matplotlib.use("Agg")`) trong `src/evaluation/plots.py`; xác minh `pytest labs/lab02/tests -v` đạt **25/25 passed**.
- [x] P4.2 — Khử trùng lặp biểu đồ và chuyển 100% sang bố cục 1 cột full-width (`max-height: 760px`), sửa CSS Q&A cards và thanh lộ trình 6 mục trên 1 hàng.
- [x] P4.3 — Tái cấu trúc `scripts/generate_html_report.py` và `scripts/report_sections.py` bám sát đúng 5 bài + Bài nâng cao trong `DESCRIPTION.md` (tách Bài 5 thành `5.1 -> 5.5`), bỏ KPSS và sai phân phụ khỏi HTML (`16` biểu đồ cốt lõi, `0` ảnh vỡ link).
- [x] P4.4 — Bổ sung bảng kiểm chứng thực đo Mean/Var (nửa 1 -> nửa 2) và đối chứng `d = 2` tại Bài 3 (`ADF p = 2.13e-14`, `Var` tăng `2.54 -> 6.73` do over-differencing), đồng thời bổ sung gợi ý tham số `s = 12, d = 1, D = 1` cho SARIMA ở Bài 3 & Bài 4.
- [x] P4.5 — Ghi đầy đủ Prompting Log vào `docs/DESCRIPTION.md` và `docs/plan-progress.status.md`.

### Bảng Trạng Thái Quyết Định (Prompting Log)

| Hạng mục | Trạng thái | Ghi chú kiểm chứng |
|---|---|---|
| Headless Matplotlib backend (`Agg`) | Confirmed | `pytest labs/lab02/tests -v`: `25 passed` (trước đó fail `test_compact_seasonal_difference_plot` do `TkAgg`). |
| Bố cục HTML theo đúng 5 bài + Bài nâng cao | Confirmed | `report/index.html` có 6 mục tương ứng đề bài, tách Bài 5 thành `5.1 -> 5.5`. |
| Khử trùng ảnh & 1 cột full-width | Confirmed | 16 ảnh Base64 độc nhất, `0` ảnh vỡ link, `grid-2col = 0`. |
| Bỏ KPSS khỏi báo cáo HTML | Confirmed | `0` lần xuất hiện KPSS trong text HTML; giữ nguyên `src/` và `tests/`. |
| Kiểm chứng `d = 2` và gợi ý `s = 12, d = 1, D = 1` | Confirmed | Tính trực tiếp từ Train `a10`: `d = 2` gây over-differencing (`Var 6.73`, `AIC 601.56`, `MAPE 23.09%`), chọn `d = 1` cho ARIMA và `d = 1, D = 1, s = 12` cho SARIMA. |

## Lưu ý kiểm chứng

Test có cảnh báo từ statsmodels và matplotlib. Dữ liệu tổng hợp và một số fold validation có cảnh báo hội tụ. Trạng thái từng mô hình và fold được ghi trong `outputs/published/lab02/metrics/summary.json`. Test đã được xem ở v14 nên kết quả v15 mang tính đối chiếu lịch sử.

## Tái lập

Từ thư mục lab, chạy `python scripts/reproduce_results.py --run-id <run_id_moi>`. Sau khi chọn run trong `config/publication.json`, chạy các script publish, sinh HTML, cập nhật walkthrough và `python scripts/sync_notebooks.py --execute`.
