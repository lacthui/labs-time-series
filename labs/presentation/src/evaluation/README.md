# Phân hệ Đo lường & Trực quan hóa L4 (`src/evaluation/`)

## 1. Thông tin chung
- **Vị trí thư mục:** `src/evaluation/`
- **Tầng kiến trúc:** `L4 Evaluation` (độc lập với L1-L3, chỉ nhận mảng/CSV dự đoán và thực tế).

## 2. Mục đích & Hợp đồng Giao tiếp
- Tính toán đầy đủ bộ metric theo đúng loại bài toán (Classification: Loss, Accuracy, Macro F1, Precision/Recall(TPR)/F1/FPR theo lớp; Regression/Time-Series: RMSE, MAE, MAPE, R2, Directional Accuracy) và sinh biểu đồ chuẩn công bố.
- **Input Contract:** Giá trị thực tế (`y_true`) và dự đoán (`y_pred`) đã đưa về đơn vị gốc.
- **Output Contract:** Bảng metrics định dạng chuẩn và đối tượng Matplotlib `fig` (hỗ trợ cả lưu PNG lẫn `plt.show()` trong notebook).

## 3. Cấu trúc Thành phần Đề xuất
- `metrics.py`, `plots.py`.

## 4. Thảo luận Kỹ thuật & Quyết định Thiết kế
- **Design Rationale:** Tách `evaluation` khỏi mô hình giúp đảm bảo mọi mô hình (Baseline và Deep Learning) đi qua cùng một công thức đo lường trung lập.
- **Quy chuẩn Biểu đồ:** Trục có tên và đơn vị đo rõ ràng; hàm vẽ trả về `fig` thay vì ép `plt.close()` ngầm.
