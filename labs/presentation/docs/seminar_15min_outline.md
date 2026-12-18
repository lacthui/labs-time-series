# Đề cương Thuyết trình 15 Phút — LLMs for Time Series (20 Slides / 7 Mục Chuẩn)

> **Cấu trúc:** 20 Slides ngang trong `presentation.html`, bám sát đúng 7 mục pipeline chuẩn của môn học (~45 giây/slide).

---

## Tổng quan Phân bổ Thời gian & Phụ trách Nội dung

| Mục Pipeline | Slides | Thời lượng | Người phụ trách nội dung |
| :--- | :--- | :--- | :--- |
| **1. Đặt vấn đề** | Slide 1 - 3 | 0:00 - 2:00 (2') | Thông & Lạc |
| **2. Khái niệm & Phương pháp** | Slide 4 - 6 | 2:00 - 4:15 (2.25') | Thông & Lạc |
| **3. Tại sao có nó (Why)** | Slide 7 - 8 | 4:15 - 5:45 (1.5') | Duy |
| **4. Ví dụ minh họa** | Slide 9 - 12 | 5:45 - 8:45 (3') | Ân |
| **5. Ưu điểm & Hạn chế** | Slide 13 - 15 | 8:45 - 11:15 (2.5') | Khôi |
| **6. Demo Compare Performance** | Slide 16 - 18 | 11:15 - 14:00 (2.75') | Ân, Khôi, Thông |
| **7. Câu hỏi thảo luận** | Slide 19 - 20 | 14:00 - 15:00 (1') | Duy & Lạc |

---

## Kịch bản Chi tiết 20 Slides

### Mục 1: Đặt vấn đề (Slides 1 - 3)
- **Slide 1 (0:00 - 0:35):** Tiêu đề & Câu hỏi trung tâm: *LLM có thay thế được SARIMA và Deep Learning?*
- **Slide 2 (0:35 - 1:15):** Define Problem: Input gồm **chuỗi số $X_{t-L+1:t}$ + ngữ cảnh văn bản $T_{\le t}$**; Output gồm **2 dạng**: dự báo số $\hat{Y}_{t+1:t+H}$ và văn bản lý giải/TSQA.
- **Slide 3 (1:15 - 2:00):** Design hệ quy chiếu: Bộ 6 metrics (`MAE`, `RMSE`, `MAPE`, `Time`, `RAM`, `VRAM`) + Rolling Window chống rò rỉ dữ liệu.

### Mục 2: Giải thích Khái niệm & Phương pháp (Slides 4 - 6)
- **Slide 4 (2:00 - 2:50):** What & Difference from?: Phân tách rạch ròi `Text LLM for TS` (backbone ngôn ngữ) với `TSFMs` (`Chronos/TimesFM` — scope khác), `PatchTST`, `SARIMA`.
- **Slide 5 (2:50 - 3:35):** 4 Nhánh tiếp cận: Direct Prompting, Partial Fine-tuning, Reprogramming, TS-MLLM đa phương thức.
- **Slide 6 (3:35 - 4:15):** Bảng so sánh cơ chế 4 nhánh: cách đưa số vào LLM, tỷ lệ tham số train và khả năng dùng ngữ cảnh.

### Mục 3: Tại sao có nó — Why (Slides 7 - 8)
- **Slide 7 (4:15 - 5:00):** 3 Động lực: Khai thác tín hiệu ngoại sinh văn bản, giải thích nguyên nhân TSQA, kỳ vọng Zero-shot/Cold-start.
- **Slide 8 (5:00 - 5:45):** Khoảng trống thực tế: Khi biến cố đột ngột xảy ra (nắng nóng, bảo trì) hoặc cần chẩn đoán AIOps, mô hình thuần số truyền thống bị bó tay.

### Mục 4: Ví dụ minh họa (Slides 9 - 12)
- **Slide 9 (5:45 - 6:30):** Kiến trúc 1 & 2: `LLMTime` (tách chữ số + rescaling, 0% train) và `One Fits All` (GPT-2 85M, bỏ tokenizer chữ, train LayerNorm).
- **Slide 10 (6:30 - 7:20):** Kiến trúc 3: `Time-LLM` — Sơ đồ 5 khối (Input+RevIN -> Patching $P=16,S=8$ -> Cross-Attention sang $V'$ từ khóa mẫu -> Frozen Llama-7B + Prompt-as-Prefix -> Linear Head).
- **Slide 11 (7:20 - 8:00):** Kiến trúc 4: `ChatTS` (Qwen2.5-14B, MLP 5 tầng nối token đúng vị trí câu + Value-Preserved Norm) & Bảng tham số tổng hợp.
- **Slide 12 (8:00 - 8:45):** Demo trực tiếp trên slide: *How it works* với số thực & Bẫy BPE Tokenization (`480` vs `481`).

### Mục 5: Ưu điểm & Hạn chế (Slides 13 - 15)
- **Slide 13 (8:45 - 9:35):** Phản biện *Tan et al. (NeurIPS 2024)*: Biểu đồ `w/o LLM` thắng `26/26` trên `Time-LLM`, giảm 33.545x tham số, nhanh hơn 1.572x.
- **Slide 14 (9:35 - 10:25):** 5 Hạn chế kỹ thuật: Bẫy BPE, Chi phí tính toán, Execution Gap, Giới hạn cửa sổ ngữ cảnh, Data Contamination & Temporal Leakage.
- **Slide 15 (10:25 - 11:15):** Bước ngoặt Đa phương thức (*Context is Key* - giảm 66,4% RCRPS, cảnh báo nhánh Causal) & Ma trận tương tác *When to Use*.

### Mục 6: Demo Compare Performance (Slides 16 - 18)
- **Slide 16 (11:15 - 12:00):** Thiết lập Experiment Kaggle (0 API key): 2 Baselines (`SARIMA`, `PatchTST`) + 4 Nhánh LLM (`Qwen2.5 No Context`, `OneFitsAll GPT-2`, `Time-LLM GPT-2`, `Qwen2.5 + Context`).
- **Slide 17 (12:00 - 13:00):** Kết quả Demo 1 (`normal_regime` — thuần số ổn định): `PatchTST` & `SARIMA` áp đảo cả sai số lẫn `Time / RAM / VRAM`.
- **Slide 18 (13:00 - 14:00):** Kết quả Demo 2 (`heatwave_event` — nắng nóng +22%): `Qwen2.5-1.5B` kèm ngữ cảnh bắt kịp bước ngoặt mà chuỗi thuần số bỏ lỡ.

### Mục 7: Câu hỏi thảo luận (Slides 19 - 20)
- **Slide 19 (14:00 - 14:30):** 3 Kết luận cốt lõi & Kiến trúc hệ thống lai (Hybrid: chạy model số nhẹ hằng ngày, kích hoạt LLM khi có biến cố).
- **Slide 20 (14:30 - 15:00):** 3 Câu hỏi thảo luận mở cho lớp & Danh mục 26 tài liệu tham khảo.
