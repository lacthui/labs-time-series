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

## Lưu ý kiểm chứng

Test có cảnh báo từ statsmodels và matplotlib. Dữ liệu tổng hợp và một số fold validation có cảnh báo hội tụ. Trạng thái từng mô hình và fold được ghi trong `outputs/published/lab02/metrics/summary.json`. Test đã được xem ở v14 nên kết quả v15 mang tính đối chiếu lịch sử.

## Tái lập

Từ thư mục lab, chạy `python scripts/reproduce_results.py --run-id <run_id_moi>`. Sau khi chọn run trong `config/publication.json`, chạy các script publish, sinh HTML, cập nhật walkthrough và `python scripts/sync_notebooks.py --execute`.
