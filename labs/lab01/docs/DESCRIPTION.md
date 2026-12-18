# Description — Lab 1: Khám phá, Tự tương quan, Phân rã & Chất lượng Dữ liệu Chuỗi Thời Gian

## 1. Đề bài / Yêu cầu Gốc

### Bài tập 1: Tính và phân tích ACF/PACF
1. Tải và xem trước dữ liệu (`head`, `info`, `plot`).
2. Tính ACF, PACF đến 40 lags.
3. Kết luận:
   - Chuỗi có tự tương quan mạnh không?
   - Có xu hướng/mùa vụ thể hiện qua ACF/PACF không?
   - Lag nào quan trọng nhất?

### Bài tập 2: Kiểm tra White Noise
1. Sinh dữ liệu white noise bằng NumPy (1000 điểm).
2. Vẽ ACF -> kiểm tra xem các lag có nằm trong ngưỡng tin cậy 95% không.
3. So sánh ACF của white noise với ACF của chuỗi AirPassengers.
4. Viết 5 dòng mô tả sự khác nhau.

### Bài tập 3: Phân rã chuỗi thời gian (Decomposition)
1. Chọn chuỗi dữ liệu theo tháng hoặc theo quý.
2. Dùng phương pháp STL hoặc classical decomposition.
3. Vẽ 4 thành phần: Observed, Trend, Seasonal, Residual.
4. Mô tả:
   - Xu hướng tăng/giảm?
   - Mùa vụ mạnh hay yếu?
   - Residual có giống white noise không?

### Bài tập 4: Kiểm tra và xử lý chất lượng dữ liệu
1. Tạo dữ liệu thiếu (NaN) giả lập hoặc dùng dataset có missing.
2. Kiểm tra missing: `isna().sum()`.
3. Xử lý missing bằng 2 cách: Forward-fill và Interpolation.
4. Phát hiện outliers bằng: Rolling mean/variance; Z-score hoặc IQR.
5. Vẽ trước và sau khi xử lý.

### Bài tập 5: Trực quan hóa dữ liệu chuỗi thời gian
1. Vẽ line chart toàn bộ chuỗi.
2. Vẽ rolling mean (`window=12`) và rolling std.
3. Vẽ seasonal plot theo tháng (đối với dữ liệu theo tháng).
4. Vẽ heatmap seasonality (`month x year`).
5. Kết luận: Xu hướng chung, các mùa vụ nổi bật, bất thường (nếu có).

### Bài tập 6: Viết báo cáo
1. Mô tả dataset
2. Kiểm tra ACF/PACF
3. Kiểm tra white noise
4. Phân rã chuỗi
5. Vấn đề chất lượng dữ liệu
6. Ý nghĩa trực quan hóa
7. Kết luận: dữ liệu có phù hợp để dự báo không.

---

## 2. Yêu cầu Mở rộng đã Thống nhất

- **Phạm vi trong/ngoài:** Trong phạm vi: EDA, ACF/PACF, kiểm tra White Noise, STL/Classical Decomposition, xử lý missing/outliers và trực quan hóa + báo cáo đánh giá tính khả thi dự báo. Ngoài phạm vi: Huấn luyện mô hình dự báo ARIMA/ML/DL (thuộc Lab 2–4).
- **Dữ liệu / Tech stack:** AirPassengers (chuỗi theo tháng, 1949–1960) & Synthetic White Noise (`numpy`, 1000 điểm); `pandas`, `matplotlib`, `seaborn`, `statsmodels`.
- **Artifacts / Báo cáo:** Hình vẽ lưu tại `outputs/runs/<run_id>/figures/` (hoặc `outputs/published/`), báo cáo tổng hợp tại `walkthrough.md` (Section 2 & 3).

---

## 3. Tiêu chí Nghiệm thu (Acceptance Criteria)

- Đầy đủ 6 bài tập với biểu đồ rõ ràng, không lỗi thực thi.
- Kết luận từng phần bám sát số liệu và biểu đồ thực đo (ngưỡng tin cậy 95% ACF, giá trị missing, số lượng outlier).
- Tuân thủ 0 emoji, code sạch trong `src/` và `pytest tests/ -q` pass 100%.
