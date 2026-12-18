# Phân hệ Kiến trúc Mô hình L2 (`src/models/`)

## 1. Thông tin chung
- **Vị trí thư mục:** `labs/presentation/src/models/`
- **Tầng kiến trúc:** `L2 Modeling` (cung cấp 2 Baselines đối chứng và 4 nhánh LLM for Time Series cho thực nghiệm Kaggle/Colab).
- **File hiện có:**
  - `__init__.py`: Khai báo package.
  - `demo_models.py`: Cài đặt `forecast_sarima`, `forecast_patchtst`, `OneFitsAllGPT2` (`forecast_one_fits_all`), `TimeLLMGPT2` (`forecast_time_llm`), `build_qwen_prompt`, `parse_forecast_numbers`, `inspect_bpe_tokenization`.

---

## 2. Mục đích & Hợp đồng Giao tiếp (Input / Output Contract)

| Thành phần | Vai trò trong Experiment | Input Contract | Output Contract |
| :--- | :--- | :--- | :--- |
| `forecast_sarima` | Baseline 1 (Thống kê `statsmodels`) | `train_series: np.ndarray`, `horizon=24`, `order=(1,1,1)`, `seasonal_order=(1,0,1,24)` | `np.ndarray` shape `(horizon,)`, dtype `float64` |
| `forecast_patchtst` | Baseline 2 (DL chuyên biệt từ `neuralforecast.models.PatchTST`) | `train_series: np.ndarray`, `horizon=24`, `input_size=72`, `max_steps=100` | `np.ndarray` shape `(horizon,)`, dtype `float64` |
| `build_qwen_prompt` + `parse_forecast_numbers` | Nhánh 1 (Direct Prompting, `context_text=None`) & Nhánh 4 (Multimodal, `context_text!=None`) trên `Qwen2.5-1.5B-Instruct` | `history_values: np.ndarray`, `horizon=24`, `context_text: Optional[str]` | Prompt `str` & `np.ndarray` shape `(horizon,)` |
| `OneFitsAllGPT2` / `forecast_one_fits_all` | Nhánh 2 (Partial Fine-tuning trên 6 tầng GPT-2: khóa Attention/FFN, train LayerNorm + Patch/Head) | `train_series: np.ndarray`, `lookback=72`, `horizon=24`, `epochs=15` | `np.ndarray` shape `(horizon,)`, dtype `float64` |
| `TimeLLMGPT2` / `forecast_time_llm` | Nhánh 3 (Reprogramming trên 6 tầng GPT-2 đóng băng 100% + Cross-Attention sang $V'=64$ prototypes + PaP) | `train_series: np.ndarray`, `lookback=72`, `horizon=24`, `epochs=15` | `np.ndarray` shape `(horizon,)`, dtype `float64` |
| `inspect_bpe_tokenization` | Kiểm tra bẫy tách từ BPE trên số thực | `tokenizer`, `sample_text: str` | `Dict` gồm `text`, `num_tokens`, `pieces` |

---

## 3. Thảo luận Kỹ thuật, Đánh đổi & Điều kiện Biên

1. **Giữ sạch Scope `LLM for Time Series`:**
   - Dùng `SARIMA` và `PatchTST` (`neuralforecast`) làm Baseline đối chứng thuần số; không dùng `Chronos`/`TimesFM` để tránh lấn sân sang chủ đề *Foundation Models for Time Series (TSFMs)*.
2. **Vì sao dùng backbone 6 tầng `GPT-2` cho Nhánh 2 & Nhánh 3:**
   - Cho phép chạy thực nghiệm thật cả 4 nhánh LLM trên GPU miễn phí của Kaggle (T4 x2) chỉ trong vài phút, đúng theo kiến trúc hỗ trợ của *One Fits All* và *Time-LLM* mà không bị quá tải VRAM như `Llama-7B`.
3. **Điều kiện biên:**
   - `train_series` truyền vào `forecast_one_fits_all` và `forecast_time_llm` phải có độ dài `> lookback + horizon`.
   - `parse_forecast_numbers` xử lý an toàn trường hợp LLM sinh thiếu số hoặc kèm văn bản thừa.
