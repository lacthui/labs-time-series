"""Regenerate Lab 2 notebooks synchronized with the 5-exercise HTML report and optionally execute them."""

import argparse
import asyncio
import sys
from pathlib import Path

import nbformat as nb

ROOT = Path(__file__).resolve().parent.parent

ROOT_SETUP = (
    "from pathlib import Path\n"
    "LAB_ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents, Path.cwd() / 'labs' / 'lab02')\n"
    "                 if (p / 'src' / 'evaluation' / 'notebook_views.py').is_file()), None)\n"
    "if LAB_ROOT is None:\n"
    "    raise FileNotFoundError('Cannot locate Lab 2 directory.')\n"
)

DATASET_LABELS = {
    "a10": "Monthly Retail Sales (a10.csv)",
    "airpassengers": "AirPassengers (airline-passengers.csv)",
}

NOTEBOOKS = {
    "01_eda.ipynb": (
        "Bài 1 — Khám Phá Dữ Liệu (EDA)",
        "show_lab02_eda",
        "| 1 | Nạp dữ liệu & artifact | Chế độ view/train, khóa split 80/20 theo thời gian | notebook_views.py | Summary |\n"
        "| 2 | Thống kê mô tả Train | N, Missing, Min, Median, Mean, Std, Max | loader.py | Bảng thống kê |\n"
        "| 3 | Trực quan hóa EDA | Overview + Rolling Mean/Std, STL, Monthly Boxplot, Heatmap | plots.py | 4 biểu đồ PNG |",
        "Kết luận Bài 1: Chuỗi có xu hướng tăng liên tục, mùa vụ chu kỳ 12 tháng rõ rệt và biên độ mở rộng dần nên không dừng.",
    ),
    "02_feature_engineering.ipynb": (
        "Bài 2, 3 & 4 — Kiểm Định ADF, Sai Phân (TH1 d=2 vs TH2 d=1, D=1, s=12) & ACF/PACF",
        "show_lab02_features",
        "| 1 | Bài 2: ADF chuỗi gốc | Kiểm định ADF + đối chiếu ngưỡng tới hạn 1%/5%/10% | stationarity.py | Bảng ADF & PNG |\n"
        "| 2 | Bài 3: Sai phân & Mean/Var | So sánh d=0, d=1, TH1 (d=2) và TH2 (d=1, D=1, s=12) | stationarity.py | Bảng & 3 PNG |\n"
        "| 3 | Bài 4: ACF & PACF | Đọc lag vượt ngưỡng 95% (phẳng + Bartlett) -> chọn tham số | stationarity.py | Bảng lag & 2 PNG |",
        "Kết luận Bài 2-4: Chuỗi gốc và d=1 chưa dừng theo ADF (p >= 0.05). Cả TH1 (d=2) và TH2 (d=1, D=1, s=12) đều đạt ADF p < 0.05; "
        "ACF cắt cụt ở lag 1 (q=1), PACF nổi bật ở lag 1-2 (p=1, 2).",
    ),
    "03_modeling.ipynb": (
        "Bài 5 — Huấn Luyện, Phần Dư & Đánh Giá: TH1 (ARIMA d=2) vs TH2 Nâng Cao (SARIMA)",
        "show_lab02_models",
        "| 1 | 5.1 Split 80/20 | Phân chia Train/Test theo thời gian, không shuffle | loader.py | Bảng & Split bar PNG |\n"
        "| 2 | 5.2 Fit & AIC/BIC | TH1: ARIMA(1,2,1), ARIMA(2,2,1) vs TH2: SARIMA(1,1,1)/(2,1,1)x(1,1,1,12) | arima_sarima.py | Bảng & AIC/BIC PNG |\n"
        "| 3 | 5.3-5.5 Phần dư & Đánh giá | Chẩn đoán 2x2, White Noise, dự báo Test & MAE/RMSE/MAPE | arima_sarima.py | 4 biểu đồ PNG |",
        "Kết luận Bài 5: TH1 (ARIMA d=2) còn tự tương quan mùa vụ mạnh ở lag 12/24 và sai số cao; "
        "TH2 nâng cao (SARIMA d=1, D=1, s=12) đạt White Noise và giảm mạnh MAE, RMSE, MAPE trên tập Test.",
    ),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dataset", choices=list(DATASET_LABELS), default="a10")
    parser.add_argument("--only", choices=list(NOTEBOOKS))
    args = parser.parse_args()
    if args.execute and sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    dataset_label = DATASET_LABELS[args.dataset]
    for filename, (title, view, roadmap, note) in NOTEBOOKS.items():
        if args.only and filename != args.only:
            continue
        setup = (
            "import sys\n" + ROOT_SETUP +
            "sys.path.insert(0, str(LAB_ROOT))\n"
            f"from src.evaluation.notebook_views import load_notebook_artifacts, {view}\n"
            'MODE = "view"\n'
            f'DATASET = "{args.dataset}"\n'
            "ART_DIR, summary = load_notebook_artifacts(LAB_ROOT, MODE)\n"
            'print("Run:", summary["run_id"], "| Dataset:", DATASET)'
        )
        notebook = nb.v4.new_notebook(
            cells=[
                nb.v4.new_markdown_cell(
                    f"# {title} — {dataset_label}\n\n"
                    "| Bước | Giai đoạn | Nội dung chi tiết | Module src/ | Artifact đầu ra |\n"
                    "|---|---|---|---|---|\n"
                    f"{roadmap}"
                ),
                nb.v4.new_code_cell(setup),
                nb.v4.new_code_cell(f"{view}(LAB_ROOT, ART_DIR, summary, dataset=DATASET)"),
                nb.v4.new_markdown_cell(note),
            ],
            metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        )
        if args.execute:
            from nbclient import NotebookClient

            NotebookClient(
                notebook,
                timeout=180,
                kernel_name="python3",
                resources={"metadata": {"path": str(ROOT)}},
            ).execute()
        nb.write(notebook, ROOT / "notebooks" / filename)
        print("[INFO] Notebook", filename, f"(dataset={args.dataset})")


if __name__ == "__main__":
    main()
