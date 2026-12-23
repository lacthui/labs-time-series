# lab01 — <Mô tả ngắn 1 dòng>

> **Mục tiêu:** ...
> **Phạm vi / Dữ liệu / Stack:** ...
> **Kiểm chứng hiện tại:** ...

---

## 1. Cấu trúc Dự án Thực tế

*(Chỉ liệt kê thư mục và tệp đã thực sự triển khai, không liệt kê tệp giả định.)*

```text
lab01/
|-- config/
|-- docs/
|   |-- DEFINE.md
|   |-- DESIGN.md
|   |-- DESCRIPTION.md
|   |-- CONSTRAINTS.md
|   |-- walkthrough.md
|   |-- plan-progress.status.md
|   |-- viva_qa.md
|-- outputs/published/
|-- scripts/
|-- src/
|-- tests/
+-- requirements.txt
```

---

## 2. Luồng Thực thi (Pipeline / System Flowchart)

```mermaid
flowchart TD
    A["Input / Raw Data"] --> B["L1 Validation & Splitting / Domain"]
    B --> C["L2 Modeling / Core Services"]
    C --> D["L3 Serving / Inference"]
    D --> E["L4 Evaluation & Published Evidence"]
    E --> F["L5 walkthrough.md / Report / UI"]
```

---

## 3. Xem Kết quả Ngay sau khi Clone

- Đọc báo cáo kỹ thuật sống tại [walkthrough.md](docs/walkthrough.md) và đặc tả tại [DEFINE.md](docs/DEFINE.md) / [DESIGN.md](docs/DESIGN.md).
- Mở báo cáo trực quan (nếu có) tại `report/index.html` hoặc notebook ở chế độ `MODE="view"`.
- Mọi bằng chứng nhẹ phục vụ đọc báo cáo đã có sẵn trong `outputs/published/`.

---

## 4. Cài đặt Môi trường & Vận hành

Xem yêu cầu Python và các thư viện đã kiểm chứng trong [requirements.txt](requirements.txt).

```powershell
pip install -r requirements.txt
pytest tests/ -q
```

- Lệnh tái lập / chạy chính: `python scripts/reproduce_results.py` (hoặc entrypoint chính của dự án).
- Khởi chạy UI (nếu có): `streamlit run app.py` hoặc FastAPI server.

---

## 5. Kết quả Chính Thực đo

*(Tóm tắt ngắn bảng kết quả trích trực tiếp từ artifact trong `outputs/published/`; chi tiết đầy đủ xem tại [walkthrough.md](docs/walkthrough.md).)*

---

## 6. Artifacts & Giới hạn

- **Git tracking:** Lưu mã nguồn, cấu hình, tests, notebooks có output và evidence nhẹ trong `outputs/published/`.
- **Local / Tải riêng:** Dữ liệu thô (`data/`), toàn bộ run gốc (`outputs/runs/<run_id>/`), checkpoint nặng và `internal_changes.md` được giữ ngoài Git. (Chỉ gắn link Release nếu gói tải thực tế đã được tạo và kiểm tra checksum.)
- **Giới hạn:** Nêu rõ điều kiện seed, ngân sách compute và các kịch bản chưa kiểm chứng.
