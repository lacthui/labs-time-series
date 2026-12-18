# Tài liệu Ôn tập & Vấn đáp Phản biện — Seminar: LLMs for Time Series

> **Mục đích:** Giúp bạn tự kiểm tra ("grill") toàn bộ kiến thức nền tảng, thiết kế thực nghiệm Demo trên Colab (`SARIMA` + `PatchTST` + `Qwen2.5-1.5B-Instruct`), và các câu hỏi phản biện thường gặp từ giảng viên/lớp.  
> **Quy ước Checklist:** Đọc câu hỏi -> Tự trả lời thành tiếng -> Đối chiếu **Tiêu chí đạt chuẩn để tick `[x]`** ngay bên dưới mỗi câu.

---

## Phần A: Phạm vi Scope, Thiết kế Demo & Lựa chọn Mô hình (Những điểm bạn đã hỏi)

### Câu 1. Bài này thuộc chủ đề "LLMs for Time Series" — làm sao để không vi phạm/lấn sân sang scope của chủ đề "Foundation Models for Time Series (TSFMs)"?
- **Trả lời chuẩn:**
  - **Text LLMs for Time Series** (chủ đề của mình) mượn mô hình ngôn ngữ lớn đã tiền huấn luyện trên văn bản (GPT-2, Llama, Qwen) rồi tìm cách đưa chuỗi số vào (qua prompt, fine-tune một phần, reprogramming hoặc đa phương thức).
  - **TSFMs** (Chronos, TimesFM, Moirai) là mô hình nền tảng được huấn luyện từ đầu chuyên biệt trên hàng tỷ điểm dữ liệu chuỗi thời gian số, không có tri thức ngôn ngữ tự nhiên.
  - Để giữ sạch scope: ta chỉ nhắc TSFMs ở **1 bảng phân tách ranh giới** (Mục 2) và **1 khuyến nghị When to Use** (Mục 5), còn trong **Demo (Mục 6)** ta dùng mô hình Deep Learning chuyên biệt thuần túy (`PatchTST`) làm đối chứng thay vì lấy `Chronos`.
- [ ] **Tiêu chí tick `[x]`:** Nêu đúng sự khác biệt cốt lõi giữa backbone *ngôn ngữ* (Text LLM) và backbone *chuỗi số* (TSFM), đồng thời giải thích được vì sao Demo chọn `PatchTST` thay cho `Chronos`.

---

### Câu 2. Vì sao Demo chọn đúng 3 model `SARIMA`, `PatchTST`, `Qwen2.5-1.5B-Instruct`? Thay thế bằng model khác được không?
- **Trả lời chuẩn:**
  - 3 model đại diện cho **3 thế hệ phương pháp**:
    1. `SARIMA`: Thống kê cổ điển (nối tiếp Lab 2, chạy CPU cực nhanh, dễ giải thích tuyến tính).
    2. `PatchTST`: Deep Learning chuyên biệt cho Time Series (import từ `neuralforecast`; chính `Time-LLM` và `One Fits All` lấy cảm hứng trực tiếp từ cơ chế *Patching* của nó).
    3. `Qwen2.5-1.5B-Instruct`: Text LLM hiện đại, chạy được cả chế độ **thuần số** lẫn **kèm ngữ cảnh văn bản**.
  - Có thể thay thế tùy mục tiêu (ví dụ `DLinear`/`LSTM` thay `PatchTST`, hoặc `GPT-2` thay `Qwen2.5`), nhưng bộ 3 trên cân bằng tốt nhất giữa tốc độ chạy Colab Free, tính đối chứng học thuật và khả năng minh họa ngữ cảnh.
- [ ] **Tiêu chí tick `[x]`:** Gọi đúng vai trò của từng model trong 3 thế hệ (Thống kê -> DL chuyên biệt -> Text LLM) và nêu được lý do nối tiếp từ Lab 2 & cơ chế Patching.

---

### Câu 3. Chạy `Qwen2.5-1.5B-Instruct` trên Google Colab mà không có API key OpenAI/Gemini thì chạy như thế nào?
- **Trả lời chuẩn:**
  - Không cần API key trả phí vì `Qwen2.5-1.5B-Instruct` là mô hình mã nguồn mở (open-weights) trên HuggingFace.
  - Trên Google Colab GPU T4 miễn phí (15 GB VRAM), ta tải trực tiếp trọng số qua `transformers` ở độ chính xác `float16` (chiếm khoảng ~3.2 GB VRAM), đủ nhẹ để chạy suy luận zero-shot và trích xuất chính xác các token BPE thật từ bộ tokenizer của mô hình.
- [ ] **Tiêu chí tick `[x]`:** Giải thích được cơ chế tải open-weights từ HuggingFace về GPU T4 trên Colab (~3 GB VRAM ở FP16) mà không cần gọi API ngoài.

---

### Câu 4. Nếu thay Model 3 bằng `GPT-2` (kiểu One Fits All) thì khác gì với `Qwen2.5-1.5B-Instruct`?
- **Trả lời chuẩn:**
  - **`GPT-2` (One Fits All / GPT4TS, ~85M–124M):** Không hiểu prompt văn bản phức tạp ở mức zero-shot. Muốn dùng cho chuỗi thời gian phải **cắt bỏ tokenizer chữ**, thay bằng lớp Patch Embedding số rồi **fine-tune** lại LayerNorm và lớp chiếu trên tập train. Chỉ demo được bài toán thuần số.
  - **`Qwen2.5-1.5B-Instruct`:** Là Instruction-tuned LLM, chạy **zero-shot qua prompt** không cần train lại trọng số, nhờ đó demo được **cả 2 mặt**: (1) bẫy BPE Tokenization khi chỉ đưa số, và (2) cải thiện dự báo khi chèn ngữ cảnh văn bản ngoại sinh.
- [ ] **Tiêu chí tick `[x]`:** Phân biệt rõ *Partial Fine-tuning bỏ tokenizer* (`GPT-2`) với *Zero-shot Prompting giữ nguyên tokenizer* (`Qwen2.5-1.5B`).

---

### Câu 5. Vì sao Model 2 (`PatchTST` từ `neuralforecast`) không phải Foundation Model? Cơ chế hoạt động của nó là gì?
- **Trả lời chuẩn:**
  - `PatchTST` là kiến trúc Deep Learning chuyên biệt gọn nhẹ (fit trực tiếp trên chuỗi đang xét, không tiền huấn luyện đa miền hàng tỷ điểm như `Chronos`), nên dùng thư viện `neuralforecast` chạy trên Colab chỉ mất vài chục giây mà vẫn giữ sạch scope.
  - Cơ chế: (1) Áp dụng **Instance Normalization (RevIN)** để chống dịch chuyển phân phối; (2) Chia chuỗi độ dài `L` thành các đoạn con (**Patches**) để giữ ngữ nghĩa cục bộ và giảm độ phức tạp Attention; (3) Đưa qua `TransformerEncoder` rồi qua `Linear Head` dự báo thẳng `H` bước.
- [ ] **Tiêu chí tick `[x]`:** Giải thích được 3 bước cốt lõi của `PatchTST` (RevIN -> Patching -> Transformer Encoder + Linear Head) và phân biệt được nó với Foundation Model.

---

### Câu 6. "Ngữ cảnh (Context)" đưa vào Model 3 là gì? Làm sao đảm bảo ngữ cảnh đó không gây Data Leakage?
- **Trả lời chuẩn:**
  - Ngữ cảnh là **thông tin văn bản ngoại sinh** giải thích nguyên nhân biến động mà chuỗi số quá khứ chưa kịp phản ánh (ví dụ: *"24h tới có đợt nắng nóng kỷ lục 39 độ C"* hoặc *"Ngày mai là ngày nghỉ lễ quốc gia, nhà máy đóng cửa"*).
  - **Chống rò rỉ dữ liệu:** Phải lọc thời gian nghiêm ngặt — chỉ được đưa các thông tin/dự báo đã công bố **trước thời điểm dự báo `t`**, tuyệt đối không dùng bài báo tổng kết viết sau khi sự kiện đã qua (tránh *Temporal Leakage* và *Description Leakage*).
- [ ] **Tiêu chí tick `[x]`:** Cho được ví dụ cụ thể về ngữ cảnh ngoại sinh và nêu rõ quy tắc mốc thời gian công bố `< t` để chống rò rỉ.

---

## Phần B: Câu hỏi Phản biện Sâu (Grill Questions cho buổi Seminar)

### Câu 7. Bẫy BPE Tokenization là gì? Tại sao tách chữ số bằng khoảng trắng (LLMTime) lại khắc phục được?
- **Trả lời chuẩn:**
  - Bộ tách từ BPE tiêu chuẩn gom chữ số theo tần suất xuất hiện trong văn bản (ví dụ `480` thành 1 token, `481` bị chẻ thành 2 token, `3.14159` bị cắt thành `3`, `.`, `14`, `159`), phá vỡ cấu trúc giá trị thập phân khiến LLM không thể làm phép toán/so sánh độ lớn nhất quán.
  - `LLMTime` khắc phục bằng cách chèn khoảng trắng giữa từng chữ số (`4 8 0`) để ép mỗi chữ số `0-9` tương ứng đúng 1 token độc lập. Tuy nhiên đánh đổi là chuỗi token bị kéo dài ra nhiều lần.
- [ ] **Tiêu chí tick `[x]`:** Lấy được ví dụ số bị chẻ token bất quy tắc bởi BPE và giải thích được cách tách từng chữ số của `LLMTime`.

---

## Phần C: Bảng Keyword Tiếng Anh Có Trong Slide (Giải thích Nhanh)

> Dùng để ôn nhanh nghĩa và vai trò của từng thuật ngữ tiếng Anh xuất hiện trên 20 slides của `presentation.html` trước khi thuyết trình.

| Keyword trong Slide | Nghĩa ngắn gọn & Vai trò trong bài | Checklist |
| :--- | :--- | :--- |
| **Backbone** | Mô hình lõi nền tảng được mượn lại (ví dụ `GPT-2`, `Llama-7B`, `Qwen2.5`). | [ ] |
| **Zero-shot / Few-shot / Cold-start** | Dự báo ngay không cần train lại (`Zero-shot`), chỉ dùng rất ít mẫu (`Few-shot`), hoặc chuỗi mới chưa có lịch sử dài (`Cold-start`). | [ ] |
| **TSFMs (Time Series Foundation Models)** | Mô hình nền tảng pretrain từ đầu trên chuỗi số (`Chronos`, `TimesFM` — thuộc scope khác). | [ ] |
| **TS-MLLM / TSQA** | Mô hình ngôn ngữ đa phương thức cho chuỗi thời gian (`ChatTS`) và bài toán hỏi đáp chuỗi thời gian (`TSQA`). | [ ] |
| **Patching ($P, S$)** | Cắt chuỗi thời gian thành các đoạn con độ dài $P$, bước trượt $S$ để giữ ngữ nghĩa cục bộ và giảm chi phí Attention. | [ ] |
| **RevIN (Instance Normalization)** | Chuẩn hóa từng cửa sổ chuỗi đầu vào về trung bình 0, phương sai 1 rồi khôi phục lại ở đầu ra để chống dịch chuyển phân phối. | [ ] |
| **Partial Fine-tuning (`LayerNorm` + `Head`)** | Khóa `Self-Attention` & `FFN`, chỉ huấn luyện lớp chuẩn hóa `LayerNorm` và lớp chiếu đầu ra (`One Fits All`). | [ ] |
| **Reprogramming & Text Prototypes ($V'$)** | Ánh xạ patch số sang không gian từ khóa mẫu $V'$ qua `Cross-Attention` để LLM đóng băng hiểu được (`Time-LLM`). | [ ] |
| **Prompt-as-Prefix (PaP)** | Ghép đoạn văn bản mô tả thống kê chuỗi (min, max, trend) vào trước chuỗi embedding làm ngữ cảnh cho LLM. | [ ] |
| **Value-Preserved Normalization** | Chuẩn hóa chuỗi về $[0,1]$ cho bộ mã hóa nhưng ghi rõ hệ số `scale` và `offset` vào prompt để không mất độ lớn đỉnh (`ChatTS`). | [ ] |
| **Alignment + SFT** | Hai giai đoạn huấn luyện TS-MLLM: căn chỉnh không gian chuỗi-văn bản (`Alignment`) rồi tinh chỉnh theo chỉ dẫn (`Supervised Fine-Tuning`). | [ ] |
| **BPE Tokenization** | Thuật toán tách từ theo tần suất (`Byte-Pair Encoding`), dễ cắt mảnh số thực một cách bất quy tắc. | [ ] |
| **Rolling Window** | Trượt cửa sổ đánh giá theo đúng thứ tự thời gian (không shuffle) để kiểm chứng mô hình thực tế. | [ ] |
| **Data Contamination / Temporal Leakage** | Rò rỉ dữ liệu chuẩn cũ vào tập pretrain LLM (`Contamination`), hoặc dùng nhầm văn bản phát hành sau mốc dự báo (`Temporal Leakage`). | [ ] |
| **Execution Gap** | Hiện tượng LLM giải thích đúng xu hướng bằng lời nhưng lại tính sai biên độ con số dự báo cụ thể. | [ ] |
| **MAE / RMSE / MAPE / RCRPS** | 3 thước đo sai số điểm chung của nhóm (`MAE`, `RMSE`, `MAPE`) và thước đo xác suất có trọng số vùng sự kiện (`RCRPS` trong *Context is Key*). | [ ] |
| **Peak RAM / Peak VRAM / ROI** | Bộ nhớ hệ thống cực đại, bộ nhớ GPU cực đại và hiệu quả chi phí đầu tư mô hình (`Return on Investment`). | [ ] |
| **Hybrid Architecture** | Kiến trúc lai: chạy mô hình nhẹ (`SARIMA`/`PatchTST`) hằng ngày, chỉ gọi LLM khi có biến cố sự kiện hoặc cần giải thích. | [ ] |
