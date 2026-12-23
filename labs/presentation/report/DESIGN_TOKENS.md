# Design Tokens — Quy chuẩn Thị giác cho Báo cáo, Slide & UI (lab04)

Tài liệu tham chiếu nhận diện thị giác nhất quán cho giao diện web (`app.py`), báo cáo HTML (`report/index.html`) và slide deck. Không thay thế yêu cầu kỹ thuật trong `DEFINE.md` hoặc `DESIGN.md`.

---

## 1. Định hướng Thị giác (Visual Direction)

- **Chế độ nền mặc định:** Light Mode sạch, tương phản cao phục vụ đọc bảng số liệu và biểu đồ khoa học; hỗ trợ thích ứng rõ ràng nếu ứng dụng cho phép chuyển Dark Mode.
- **Quy tắc phân bổ cảm nhận:** 65% nền trung tính/bề mặt sáng, 20% màu nhấn chủ đạo, 10% sắc độ phụ/viền phân vùng, 5% chữ tối & chi tiết tương phản.
- **Kỷ luật nội dung:** Một màn hình/slide giữ một trọng tâm; biểu đồ và bảng số liệu phải rõ ràng hơn hiệu ứng trang trí; không dùng hiệu ứng kính mờ hoặc glow sau bảng dữ liệu dài.

---

## 2. Color Tokens

| Token | Hex Đề xuất | Vai trò |
|---|---|---|
| `--color-primary` | `#1E3A8A` (hoặc `#7A2CFF`) | Hành động chính, tiêu đề nhấn, trạng thái active |
| `--color-accent` | `#2563EB` (hoặc `#B84DFF`) | Điểm nhấn phụ, liên kết điều hướng |
| `--color-bg` | `#F8FAFC` | Nền trang tổng thể |
| `--color-surface` | `#FFFFFF` | Card, bảng, panel nội dung |
| `--color-surface-alt` | `#F1F5F9` | Header bảng, panel phụ |
| `--color-text` | `#0F172A` | Nội dung chữ chính (đạt contrast >= 4.5:1) |
| `--color-muted` | `#475569` | Nội dung phụ, caption |
| `--color-border` | `#E2E8F0` | Viền phân tách (không dùng thay focus indicator) |

### Semantic Status Tokens
| Vai trò | Hex | Lưu ý |
|---|---|---|
| `--status-success` | `#15803D` | Luôn kèm text hoặc nhãn (không chỉ dùng màu) |
| `--status-warning` | `#A16207` | Cảnh báo, không nhầm với accent |
| `--status-error` | `#B91C1C` | Lỗi kèm mô tả nguyên nhân |
| `--status-info` | `#1D4ED8` | Thông tin / metadata |

---

## 3. Typography & Spacing Scale

- **Font chữ:** `Be Vietnam Pro` (hoặc `Inter`, `system-ui`, `sans-serif`) có đầy đủ dấu Tiếng Việt; ưu tiên lưu font local trong `report/assets/fonts/` nếu cần trình chiếu offline.
- **Font số & code:** `ui-monospace`, `JetBrains Mono`, `Consolas`, bật `font-variant-numeric: tabular-nums` cho mọi cột số liệu trong bảng.
- **Kích thước tham chiếu cho Slide 1280 x 720:** Cover `48-52px`, Slide Heading `30-32px`, Subheading `20-24px`, Body `15-18px`, Caption `12-14px`, Safe Margin `34px` dọc / `52px` ngang.
- **Spacing Scale:** Bội số chuẩn `4, 8, 12, 16, 24, 32, 40, 48, 64px`.
- **Border Radius:** Panel `16-24px`, Card `12-16px`, Control `8-12px`.

---

## 4. Quy tắc Trực quan hóa Dữ liệu (Data Visualization)

- Dùng bảng màu phân biệt rõ cho từng series mô hình (ví dụ: Thực tế `#0F172A` nét liền, Baseline 1 `#64748B` nét chấm, Baseline 2 `#A16207` nét dash-dot, Mô hình lõi 1 `#2563EB` nét liền, Mô hình lõi 2 `#7A2CFF` nét đứt).
- Luôn ghi tên trục kèm đơn vị đo thực tế (`VND`, `USD`, `Epoch`, `Step`, `%`).
- Dữ liệu minh họa (chưa chạy thật) phải gắn nhãn rõ `"Minh họa — chưa phải kết quả thực nghiệm"`; vùng dự báo tương lai tách biệt khỏi vùng đã có giá trị thực tế.
- Không cắt méo trục tung để phóng đại khác biệt giữa các mô hình.

---

## 5. Kiểm tra Nhất quán Trước khi Chốt

- Không tự đổi palette/font tùy hứng giữa các trang hoặc slide.
- Mở trình duyệt kiểm tra độ tương phản (>= 4.5:1 chữ thường, >= 3:1 chữ lớn), lỗi tràn khung ngang/dọc, phím tắt điều hướng và hiển thị tiếng Việt có dấu.
- Công thức toán học dùng MathJax/KaTeX SVG local hoặc Unicode sạch; cấm để raw LaTeX (`\frac`, `\beta`) lộ trên trình duyệt.
