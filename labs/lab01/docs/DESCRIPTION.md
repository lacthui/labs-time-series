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

### Bài tập 6: Viết báo cáo gồm:
1. Mô tả dataset
2. Kiểm tra ACF/PACF
3. Kiểm tra white noise
4. Phân rã chuỗi
5. Vấn đề chất lượng dữ liệu
6. Ý nghĩa trực quan hóa
7. Kết luận: dữ liệu có phù hợp để dự báo không

### Bộ Câu hỏi Lý thuyết & Phân tích Lab 1 (Câu 1 – Câu 12)
1. Tự tương quan (autocorrelation) là gì? Nó giúp nhận diện điều gì trong chuỗi thời gian?
2. Sự khác nhau giữa ACF và PACF là gì? Lag quan trọng được hiểu như thế nào?
3. Thế nào là white noise? Làm sao biết một chuỗi có phải white noise?
4. Chuỗi white noise có dùng được để dự báo không? Vì sao?
5. Phân rã chuỗi thời gian gồm những thành phần nào? Mỗi thành phần mang ý nghĩa gì?
6. Phân biệt phân rã cộng và phân rã nhân (additive vs multiplicative).
7. Nêu 3 loại lỗi chất lượng dữ liệu phổ biến trong chuỗi thời gian.
8. Có những cách nào để xử lý missing values trong dữ liệu chuỗi thời gian?
9. Rolling mean được dùng để kiểm tra điều gì trong dữ liệu?
10. Biểu đồ ACF giúp ta nhận biết mùa vụ như thế nào?
11. Khi residual của decomposition giống white noise, điều đó có ý nghĩa gì?
12. Vì sao trực quan hóa dữ liệu là bước quan trọng trong phân tích chuỗi thời gian?

---

## 2. Yêu cầu Mở rộng đã Thống nhất (Qua Thảo luận)

- **Phạm vi trong/ngoài:**
  - *Trong phạm vi:* EDA, `head`/`info`/`plot`, ACF/PACF (40 lags, dùng `bartlett_confint=False` cho kiểm định White Noise dải phẳng), White Noise (`N=1000`, vẽ cả chuỗi 1000 điểm và so sánh ACF), STL & Classical Multiplicative Decomposition (kèm ACF Residual), Kiểm tra & xử lý chất lượng dữ liệu (ưu tiên **phát hiện outlier với IQR trước**, đối chiếu Rolling mean/std & Z-score, rồi mới xử lý missing bằng `ffill` & `interpolate`), Trực quan hóa mùa vụ (Rolling `w=12`, Seasonal plot, Heatmap có số liệu), Giải đáp 12 câu hỏi lý thuyết và Phụ lục mở rộng (Phân phối Histogram/KDE trục Y nguyên + Boxplot, Lag Plot lag 1 & lag 12).
  - *Ngoài phạm vi:* Huấn luyện mô hình dự báo ARIMA/SARIMA, XGBoost, LSTM (thuộc Lab 2–4).
- **Dữ liệu / Tech stack:** `AirPassengers` (`1949-01` đến `1960-12`, 144 quan sát theo tháng, `freq="MS"` -> 1 lag = 1 tháng) & Synthetic White Noise (`numpy`, `N=1000`, `seed=42`); `pandas`, `matplotlib`, `seaborn`, `statsmodels`.
- **Artifacts / Báo cáo:**
  - Evidence xuất bản tại `outputs/published/lab01/` (`metrics/summary.json`, `plots/*.png`, `config.yaml`, `environment_snapshot.json`, `provenance.json`).
  - Notebook Dual-Mode (`MODE="view" | "prepare"`): `notebooks/lab01_eda.ipynb`.
  - HTML Report Tiếng Việt có dấu, layout 1 cột full-width: `report/index.html`.
  - Tài liệu báo cáo sống & tổng hợp viết Report PDF: `docs/walkthrough.md` và `docs/plan-progress.status.md`.

---

## 3. Tiêu chí Nghiệm thu (Acceptance Criteria)

- Đầy đủ 6 bài tập + 12 câu hỏi lý thuyết với biểu đồ tách bạch từng ý, đầy đủ legend, Tiếng Việt có dấu rõ ràng.
- Dải tin cậy 95% trên biểu đồ kiểm định White Noise dùng `bartlett_confint=False` khớp 100% với số liệu định lượng.
- Bài 4 thực hiện đúng thứ tự: kiểm tra `isna().sum()` -> phát hiện outlier với **IQR trước** -> xử lý missing bằng `ffill` & `interpolate` -> vẽ Trước & Sau.
- Tuân thủ 0 emoji, code sạch L0–L4 trong `src/` và `pytest tests/ -q` pass 100%.
