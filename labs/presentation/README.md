# Seminar: LLMs for Time Series (Mô hình Ngôn ngữ Lớn cho Dữ liệu Chuỗi Thời Gian)

Module seminar chuyên đề về việc ứng dụng và phản biện Mô hình Ngôn ngữ Lớn (LLMs) cho bài toán dự báo và phân tích chuỗi thời gian, bao gồm báo cáo học thuật, đề cương thuyết trình 15 phút, ứng dụng web tương tác (SPA) và khung thực nghiệm đối chứng mô hình.

## 1. Cấu trúc thư mục

| Thành phần | Mô tả |
| :--- | :--- |
| [presentation.html](presentation.html) | Ứng dụng web thuyết trình tương tác (SPA) kèm đồng hồ đếm ngược 15:00, mô phỏng bẫy BPE Tokenization, 3 biểu đồ benchmark Chart.js, ma trận quyết định và 26 tài liệu tham khảo. |
| [docs/seminar_full_report.md](docs/seminar_full_report.md) | Báo cáo học thuật đầy đủ 8 mục: Đặt vấn đề, phân loại 4 nhánh phương pháp, cơ sở lý thuyết, 4 công trình cột mốc (LLMTime, One Fits All, Time-LLM, ChatTS), tiêu chí When to Use, so sánh thực nghiệm (Tan et al. 2024, Time-MMD, CiK), kịch bản Demo chống rò rỉ và câu hỏi thảo luận. |
| [docs/seminar_15min_outline.md](docs/seminar_15min_outline.md) | Bản tóm lược trực quan phục vụ seminar 15 phút kèm phân bổ thời lượng từng phần. |
| `report/assets/` | 48 hình ảnh biểu đồ và minh họa đã được tách sạch từ hai file Markdown báo cáo. |
| `src/` & `notebooks/` | Khung mã nguồn và notebook phục vụ Demo thực nghiệm đối chứng giữa các nhóm mô hình (Statistical/DL nhẹ, TSFM thuần số, Text LLM thuần số, Multimodal LLM). |
| `config/`, `outputs/`, `scripts/`, `tests/` | Cấu hình, artifact thực nghiệm, script tiện ích và kiểm thử tự động theo chuẩn `Project-Skeleton`. |

## 2. Hướng dẫn sử dụng nhanh

1. **Mở slide thuyết trình tương tác:** Mở trực tiếp file `presentation.html` trên trình duyệt web bất kỳ (Chrome, Edge, Firefox).
2. **Đọc báo cáo chi tiết:** Xem [docs/seminar_full_report.md](docs/seminar_full_report.md) hoặc bản rút gọn 15 phút tại [docs/seminar_15min_outline.md](docs/seminar_15min_outline.md).
3. **Chạy kiểm thử khung code:**
   ```bash
   pytest labs/presentation/tests -q
   ```

## 3. Kế hoạch Demo đối chứng mô hình (Mục 6.4)

- **Chống rò rỉ dữ liệu:** Áp dụng Rolling/Expanding Window Backtesting trên dữ liệu mới hoặc mốc hold-out sau ngày phát hành checkpoint, chuẩn hóa riêng trên từng cửa sổ huấn luyện.
- **4 nhóm đối chứng dự kiến:**
  1. Thống kê / DL nhẹ: `Seasonal Naive`, `ARIMA`, `DLinear` / `PatchTST`.
  2. TSFM thuần số: `Chronos` / `TimesFM`.
  3. Text LLM thuần số: `LLMTime` / Direct Prompt không ngữ cảnh (minh họa bẫy tách token BPE và độ trễ).
  4. Multimodal / Context-Aided LLM: Direct Prompt kèm ngữ cảnh sự kiện (kiểu `Context is Key` / `Time-MMD`) hoặc `ChatTS`.
