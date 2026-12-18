# DESIGN — Kiến trúc Kỹ thuật Lab 4

## 1. Kiến trúc Phân tầng (Clean Architecture L0–L4)

| Tầng | Thư mục | Vai trò trong Lab 4 |
|---|---|---|
| L0 | `src/utils/` | Config loader, seed cố định (`random`, `numpy`, `torch`, CUDA), provenance |
| L1 | `src/datasets/` | Nạp Electricity Load + Weather, chronological split `70/15/15`, `StandardScaler` fit-on-train, tạo cửa sổ trượt 3D `(N, 24, 4)` cho LSTM và bảng phẳng + rolling (6h, 24h, trend) cho XGBoost |
| L2 | `src/models/` & `src/training/` | Định nghĩa VAR wrapper, XGBoost trainer (early stopping trên Val), PyTorch `LSTMForecaster` (`LSTM(64)->LSTM(32)->Dense(1)`), vòng lặp train & 1-batch sanity check |
| L3 | `src/predict/` | Dự báo 1-step và Walk-forward Backtesting engine cho cả 3 mô hình |
| L4 | `src/evaluation/` | `inverse_transform` về đơn vị `load` gốc, tính RMSE/MAE/MAPE, vẽ biểu đồ so sánh & learning curves |

---

## 2. Chữ ký Tensor & Dữ liệu

- **LSTM Input:** `torch.Tensor` shape `(batch_size, 24, 4)` (4 kênh: `load`, `temperature`, `humidity`, `wind_speed`).
- **LSTM Output:** `torch.Tensor` shape `(batch_size, 1)` dự báo `load_{t+1}` đã chuẩn hóa.
- **XGBoost Input:** `np.ndarray` / `pd.DataFrame` shape `(N, 24 * 4 + rolling_features_count)`.
- **VAR Input:** `pd.DataFrame` shape `(T_train, 4)` đã kiểm định/làm dừng.

---

## 3. Rủi ro Kỹ thuật & Biện pháp

- **Data Leakage từ Scaler hoặc Rolling Features:** `StandardScaler` bắt buộc fit trên Train 70%; Rolling mean 6h / std 24h cho XGBoost chỉ dùng dữ liệu đến thời điểm `t` (hoặc `t-1` tùy định nghĩa target `t+1`) không chạm tương lai.
- **Overfitting ở LSTM:** Theo dõi `val_loss` song song `train_loss`, dùng early stopping và kiểm tra chênh lệch hiệu năng Train vs Val/Test.
- **Sai khác thang đo khi so sánh VAR vs XGBoost vs LSTM:** Mọi metric RMSE, MAE, MAPE bắt buộc tính sau khi đưa dự báo về cùng thang đo gốc của `load`.
