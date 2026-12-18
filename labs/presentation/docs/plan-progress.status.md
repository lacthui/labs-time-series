# Kế hoạch Triển khai Chi tiết, Hướng dẫn Thực hiện & Phân công Nhóm — LLMs for Time Series

> **Module:** `labs/presentation/` | **Nhánh Git:** `presentation`  
> **Chủ đề:** LLMs for Time Series (Mô hình Ngôn ngữ Lớn cho Dữ liệu Chuỗi Thời Gian)  
> **Cấu trúc tài liệu này:** Với mỗi thành viên, hệ thống chỉ rõ **Task cần làm**, **Hướng dẫn từng bước**, **Output phải nộp**, và **Kiến thức liên quan bắt buộc phải hiểu**.

---

## 1. Bản đồ File Sở hữu (File Ownership)

| Nhóm công việc | File / Thư mục chính | Người chính | Phối hợp |
| :--- | :--- | :--- | :--- |
| **Điều phối, Scope & Báo cáo chuẩn** | `README.md`, `plan-progress.status.md`, `docs/seminar_full_report.md` | **Lạc** | Duy, Khôi |
| **Code lõi & Notebook Colab Demo** | `src/datasets/demo_data.py`, `src/models/demo_models.py`, `src/evaluation/benchmark.py`, `notebooks/demo_llm_vs_ts_colab.ipynb` | **Ân** | Khôi (`SARIMA`), Lạc |
| **Baseline & Phản biện Học thuật** | `src/evaluation/`, `docs/viva_qa.md`, `tests/test_demo_pipeline.py` | **Khôi** | Ân, Lạc |
| **Kịch bản 15 phút & Trình chiếu** | `docs/seminar_15min_outline.md`, `presentation.html` | **Duy** | Lạc, Thông |
| **Rà soát Slide & Tổng hợp Bảng kết quả** | `presentation.html` (Slide 1-6, 17-18), `report/assets/` | **Thông** | Duy, Lạc |

---

## 2. Chi tiết Task, Hướng dẫn, Output & Kiến thức cho Từng Thành viên

### 2.1. Lạc (Điều phối, Kiểm soát Scope & Tổng duyệt)

- **Tasks & Hướng dẫn thực hiện từng bước:**
  1. **Kiểm soát ranh giới Scope:** Đọc rà lại toàn bộ `docs/seminar_full_report.md` và `presentation.html` đảm bảo nhóm không giảng sâu vào kiến trúc `Chronos`/`TimesFM` (thuộc chủ đề TSFMs), chỉ dùng `TSFMs` ở bảng phân tách ranh giới (Slide 4) và khuyến nghị *When to Use*.
  2. **Kiểm tra chống rò rỉ dữ liệu & 6 Metrics:** Kiểm tra hàm `get_eval_windows` (`src/datasets/demo_data.py`) và `profile_execution` (`src/evaluation/benchmark.py`) để chắc chắn số liệu Ân & Khôi xuất ra dùng chung 1 thước đo (`MAE`, `RMSE`, `MAPE`, `Time_s`, `Peak_RAM_MB`, `Peak_VRAM_MB`).
  3. **Tổng duyệt & Grill nhóm:** Tổ chức 1 buổi chạy thử 15 phút cho Duy, hỏi ngẫu nhiên mỗi thành viên 2-3 câu trong `docs/viva_qa.md`.
- **Output cần nộp:**
  - Bản `presentation.html` và `docs/seminar_full_report.md` đã rà soát sạch lỗi logic/scope.
  - Bảng xác nhận số liệu Colab của Ân & Khôi trước khi Thông điền vào Slide 17-18.
- **Kiến thức liên quan cần hiểu:**
  - Sự khác biệt bản chất giữa **Text LLM for TS** (mượn backbone ngôn ngữ) và **TSFM** (pretrain trên chuỗi số thuần túy).
  - Giao thức **Rolling/Expanding Window Backtesting** và 3 dạng rò rỉ dữ liệu (*Pretraining Contamination*, *Temporal Leakage*, *Description Leakage*).
- **Checklist nghiệm thu:**
  - [x] **L1:** Chuẩn hóa cấu trúc `labs/presentation/`, tách 48 ảnh ra `report/assets/`.
  - [x] **L2:** Chốt bộ 3 model Demo (`SARIMA`, `PatchTST`, `Qwen2.5-1.5B-Instruct`) và 6 metrics.
  - [ ] **L3:** Duyệt số liệu Colab của Ân & Khôi và ký xác nhận đưa lên Slide 17-18.
  - [ ] **L4:** Tổng duyệt chạy thử 15 phút với cả 5 thành viên.

---

### 2.2. Ân (Kiến trúc Deep Learning/LLM & Colab Demo)

- **Tasks & Hướng dẫn thực hiện từng bước:**
  1. **Nắm vững Mục 4 (Slides 9-12):** Đọc kỹ mục 4 trong `docs/seminar_full_report.md` về `LLMTime`, `One Fits All`, `Time-LLM` và `ChatTS` để giải thích lại cho nhóm khi tổng duyệt và sẵn sàng trả lời câu hỏi kỹ thuật sâu.
  2. **Chạy Demo trên Google Colab (0 API key):**
     - Upload `labs/presentation/` lên Google Drive (hoặc clone repo trên Colab), mở `notebooks/demo_llm_vs_ts_colab.ipynb`.
     - Chọn `Runtime -> Change runtime type -> T4 GPU`.
     - Bỏ comment dòng `!pip install -q statsmodels torch transformers accelerate matplotlib pandas` ở Cell 1 và chạy lần lượt từ Cell 1 đến Cell 6.
     - Kiểm tra output của `inspect_bpe_tokenization()` xem chuỗi `"480, 481, 3.14159, 325.4"` bị Qwen tokenizer tách thành bao nhiêu mảnh.
     - Nếu `Qwen2.5-1.5B-Instruct` xuất chữ giải thích kèm số làm `parse_forecast_numbers` thiếu số, điều chỉnh lại prompt trong `build_qwen_prompt()` hoặc `max_new_tokens=200`.
- **Output cần nộp:**
  - File notebook `demo_llm_vs_ts_colab.ipynb` đã chạy đầy đủ output trên Colab T4.
  - Bảng số liệu `summary_df` (đủ 6 metrics cho `PatchTST`, `Qwen2.5 No Context`, `Qwen2.5 + Context` trên cả 2 cửa sổ `normal_regime` và `heatwave_event`).
  - Ảnh biểu đồ đường dự báo 2 cửa sổ lưu thành `report/assets/demo_comparison.png` và log tách token BPE thật.
- **Kiến thức liên quan cần hiểu:**
  - Cơ chế **Patching** + **RevIN** trong `PatchTST` (`neuralforecast`) và vì sao `Time-LLM` dùng Cross-Attention ánh xạ sang $V'$ từ khóa mẫu (text prototypes) + `Prompt-as-Prefix`.
  - Cơ chế **MLP 5 tầng + nối token đúng vị trí** và **Value-Preserved Normalization** của `ChatTS`.
  - Cách tính bộ nhớ **Peak RAM** (`tracemalloc`) và **Peak VRAM** (`torch.cuda.max_memory_allocated()`) ở độ chính xác `float16`.
- **Checklist nghiệm thu:**
  - [ ] **A1:** Chạy trơn tru toàn bộ notebook trên Colab T4 không lỗi OOM.
  - [ ] **A2:** Nộp bảng `summary_df` + ảnh `demo_comparison.png` + log BPE cho Lạc & Thông.
  - [ ] **A3:** Tự kiểm tra và tick `[x]` Câu 3, 4, 5, 7 trong `docs/viva_qa.md`.

---

### 2.3. Khôi (Baseline `SARIMA`, Kiểm toán Rò rỉ & Phản biện)

- **Tasks & Hướng dẫn thực hiện từng bước:**
  1. **Chạy & Kiểm chứng Baseline `SARIMA`:**
     - Chạy hàm `forecast_sarima()` trong `src/models/demo_models.py` (qua notebook hoặc script Python) trên 2 cửa sổ `normal_regime` và `heatwave_event`.
     - Kiểm tra xem `order=(1,1,1), seasonal_order=(1,0,1,24)` có hội tụ tốt không; nếu sai số cao trên `normal_regime`, thử điều chỉnh nhẹ `order` để có mốc baseline chuẩn xác.
  2. **Kiểm toán Chống Rò rỉ & Chạy Unit Test:**
     - Đọc `src/datasets/demo_data.py` xác nhận tập `train_history` kết thúc đúng trước `test_future` và `context_text` của `heatwave_event` không chứa đáp án số tương lai.
     - Chạy lệnh `pytest labs/presentation/tests -q` và `pytest tests/test_skeleton_integrity.py -q` xác nhận 100% pass.
  3. **Chuẩn bị Mục 5 (Slides 13-15) & Phản biện:**
     - Đối chiếu lại mọi con số trên Slide 13 (*Tan et al. 2024*: thắng 26/26, nhanh hơn 1.572x, giảm 33.545x tham số) và Slide 15 (*Context is Key*: giảm 66,4% RCRPS).
- **Output cần nộp:**
  - Bảng số liệu 6 metrics của `SARIMA` trên 2 cửa sổ để ghép chung vào bảng `summary_df` với Ân.
  - Log chạy pass `pytest` (`14 passed` và `3 passed`).
  - Bản ghi chú các điểm phản biện trọng tâm sẵn sàng trả lời câu hỏi khó từ lớp.
- **Kiến thức liên quan cần hiểu:**
  - Vì sao `SARIMA` có tham số mùa vụ `s=24` (chu kỳ 24 giờ/ngày cho dữ liệu điện năng).
  - Nội dung 2 phép thử phủ định của **Tan et al. (NeurIPS 2024)**: *Shuffling Test* và *Re-initialization Test*.
  - Hiện tượng **Execution Gap** (giải thích đúng xu hướng nhưng tính sai con số) và rủi ro **Data Contamination** trên các tập ETT/Electricity.
- **Checklist nghiệm thu:**
  - [ ] **K1:** Nộp số liệu 6 metrics của `SARIMA` trên cả 2 cửa sổ.
  - [ ] **K2:** Xác nhận `pytest` pass 100% sau khi nhóm hoàn tất chỉnh sửa cuối.
  - [ ] **K3:** Ôn và tick `[x]` toàn bộ 7 câu trong `docs/viva_qa.md`.

---

### 2.4. Duy (Thuyết trình chính — Dẫn dắt 15 Phút & Điều khiển Slide)

- **Tasks & Hướng dẫn thực hiện từng bước:**
  1. **Luyện nói theo kịch bản 20 Slides:** Đọc kỹ `docs/seminar_15min_outline.md`, phân bổ đúng nhịp ~45 giây/slide để nói trọn 7 mục trong 13:30 - 14:30 phút (chừa thời gian hỏi đáp).
  2. **Luyện thao tác live trên `presentation.html`:**
     - Mở file `presentation.html` bằng Chrome/Edge ở chế độ toàn màn hình (`F11`).
     - Tập dùng phím `<- / ->` hoặc `Space` chuyển slide mượt mà.
     - Tập bấm trực tiếp **3 điểm tương tác**: Slide 12 (nhập thử số vào widget BPE Tokenizer), Slide 13 (chuyển tab *Tham số* / *Thời gian*), Slide 15 (chọn các kịch bản *When to Use*), và Slide 20 (bấm *Xem 26 Tài liệu Tham khảo* nếu giảng viên hỏi nguồn).
  3. **Điều phối phần Thảo luận (Slides 19-20):** Nêu rõ 3 kết luận chính và đặt 3 câu hỏi mở cho lớp.
- **Output cần nộp:**
  - File ghi chú nhịp thời gian cá nhân (hoặc bản luyện tập chạy thử đạt mốc < 15 phút).
  - Slide 19-20 trình bày trôi chảy kèm phần dẫn dắt Q&A.
- **Kiến thức liên quan cần hiểu:**
  - Mạch logic kết nối 7 mục: *Đặt vấn đề -> Khái niệm & Ranh giới -> Why -> Kiến trúc minh họa -> Phản biện ưu/nhược điểm -> Demo thực tế -> Kết luận Hybrid*.
  - Ý nghĩa câu chuyện giữa **Slide 17** (chuỗi ổn định: `PatchTST/SARIMA` thắng tuyệt đối) và **Slide 18** (có nắng nóng 39°C: `Qwen2.5 + Context` thắng nhờ đọc hiểu cảnh báo).
- **Checklist nghiệm thu:**
  - [ ] **D1:** Chạy thử đủ 20 slides trong <= 14:30 phút, không đọc vấp công thức/tên model.
  - [ ] **D2:** Thao tác thành thạo 3 widget tương tác trực tiếp trên `presentation.html`.
  - [ ] **D3:** Ôn và tick `[x]` Câu 1, 2, 6, 7 trong `docs/viva_qa.md`.

---

### 2.5. Thông (Kiểm tra Slide & Tổng hợp Kết quả Demo)

- **Tasks & Hướng dẫn thực hiện từng bước:**
  1. **Nắm vững Mục 1 & Mục 2 (Slides 1-6):**
     - Đọc kỹ Slide 2: Hiểu rõ **Input** có thể là số + văn bản, **Output** gồm 2 dạng (chuỗi số dự báo và văn bản giải thích).
     - Đọc kỹ Slide 3: Nhớ tên 6 thước đo (`MAE`, `RMSE`, `MAPE`, `Time`, `RAM`, `VRAM`).
     - Đọc kỹ Slide 4-6: Biết cách phân biệt bài của nhóm mình (**Text LLM**: mượn GPT-2/Llama/Qwen) khác với **TSFM** (Chronos — chủ đề của nhóm khác).
  2. **Kiểm tra lỗi hiển thị trên 20 Slides:**
     - Mở `presentation.html` trên trình duyệt, bấm đi hết từ Slide 1 đến Slide 20; kiểm tra xem có chữ nào bị tràn khung, công thức toán nào không render được, hoặc lỗi chính tả tiếng Việt không. Nếu thấy lỗi, chụp ảnh màn hình gửi Lạc sửa ngay.
  3. **Cập nhật kết quả Demo vào Slide 17 & Slide 18:**
     - Nhận bảng `summary_df` từ Ân và Khôi.
     - Mở `presentation.html` bằng VS Code, tìm cụm `[Run Colab]` ở **Slide 17** và **Slide 18**, thay thế đúng từng ô (`MAE`, `RMSE`, `MAPE`, `Time`, `Peak RAM`, `Peak VRAM`) bằng số thật (làm tròn 2 chữ số thập phân).
     - Chép file ảnh biểu đồ `demo_comparison.png` do Ân gửi vào thư mục `labs/presentation/report/assets/`.
- **Output cần nộp:**
  - Danh sách các lỗi hiển thị/chính tả (nếu có) sau khi rà hết 20 slides.
  - File `presentation.html` đã điền đầy đủ số liệu thật ở Slide 17 và Slide 18 (không còn chữ `[Run Colab]`).
  - Ảnh `report/assets/demo_comparison.png` đã lưu đúng thư mục.
- **Kiến thức liên quan cần hiểu (Mức cơ bản bắt buộc):**
  - Hiểu ý nghĩa của **MAE** (sai số trung bình tuyệt đối), **RMSE** (phạt nặng sai số lớn), **MAPE (%)** (sai số phần trăm).
  - Hiểu vì sao không được xáo trộn (shuffle) dữ liệu chuỗi thời gian khi chia Train/Test (vì làm lộ tương lai vào quá khứ).
  - Hiểu lý do nhóm chọn 3 model `SARIMA` (Thống kê) vs `PatchTST` (DL chuyên biệt) vs `Qwen2.5` (Text LLM).
- **Checklist nghiệm thu:**
  - [ ] **T1:** Kiểm tra đủ 20 slides trên trình duyệt, xác nhận không vỡ giao diện.
  - [ ] **T2:** Thay xong toàn bộ ô `[Run]` ở Slide 17-18 bằng số liệu thật từ Kaggle.
  - [ ] **T3:** Trả lời trôi chảy và tick `[x]` **Câu 1 đến Câu 5** trong `docs/viva_qa.md`.

---

## 3. Lộ trình Thực thi Theo Giai đoạn (Timeline & Dependencies)

| Giai đoạn | Công việc chính | Phụ trách | Phụ thuộc | Trạng thái |
| :--- | :--- | :--- | :--- | :--- |
| **GĐ 1: Chuẩn hóa Repo & Tài liệu** | Refactor thư mục `labs/presentation/`, tách 48 ảnh, viết `README.md`, `seminar_full_report.md` | Lạc | Không | `Done` |
| **GĐ 2: Dựng Slide 20 trang & Bộ Q&A** | Xây dựng `presentation.html` (20 slides ngang, KaTeX), `seminar_15min_outline.md`, `viva_qa.md` | Lạc, Duy, Khôi | Sau GĐ 1 | `Done` |
| **GĐ 3: Dựng khung Code & Test** | Viết `demo_data.py`, `benchmark.py`, `demo_models.py`, `demo_llm_vs_ts_colab.ipynb`, `test_demo_pipeline.py` | Lạc, Duy, Ân | Sau GĐ 1 | `Done` |
| **GĐ 4: Chạy Colab lấy số liệu thật** | Chạy `SARIMA`, `PatchTST`, `Qwen2.5-1.5B` trên Colab T4; xuất bảng 6 metrics & biểu đồ | **Ân, Khôi** | Sau GĐ 3 | `In Progress` |
| **GĐ 5: Điền số liệu & Rà soát UI** | Cập nhật số liệu thật vào Slide 17-18; rà lỗi hiển thị 20 slides; lưu ảnh vào `report/assets/` | **Thông, Lạc** | Sau GĐ 4 | `Pending` |
| **GĐ 6: Tổng duyệt & Grill Vấn đáp** | Duy tập nói 15 phút (20 slides); cả 5 bạn tự kiểm tra checklist `viva_qa.md` | **Cả nhóm (5 bạn)** | Sau GĐ 5 | `Pending` |
