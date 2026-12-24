"""Regenerate Lab 2 notebooks from the published run and optionally execute them."""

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

NOTEBOOKS = {
    "01_eda.ipynb": (
        "EDA trên Train", "show_eda",
        "| 1 | Nạp artifact | Chọn chế độ view hoặc train | notebook_views.py | Summary |\n"
        "| 2 | EDA | Thống kê, rolling, phân phối và mùa vụ cho hai dataset | exploration.py | Bảng và PNG |\n"
        "| 3 | Outlier | Đối chiếu IQR với trung vị cùng tháng | exploration.py | Bảng ngữ cảnh |",
        "Đọc xu hướng và biên độ theo thời gian ở ô trên bên trái. Dùng phân phối theo tháng và heatmap để kiểm tra mùa vụ. Các thống kê chỉ sử dụng Train.",
    ),
    "02_feature_engineering.ipynb": (
        "Feature Engineering", "show_features",
        "| 1 | Nạp artifact | Chọn chế độ view hoặc train | notebook_views.py | Summary |\n"
        "| 2 | Biến đổi | So sánh raw, log và các sai phân | exploration.py | Bảng ADF/KPSS và PNG |\n"
        "| 3 | ACF/PACF | Đọc lag thường và lag mùa vụ | stationarity.py | Bảng lag |",
        "ADF kiểm tra nghiệm đơn vị và KPSS kiểm tra giả thuyết dừng. Khi hai kiểm định khác nhau, xem thêm đồ thị và lag mùa vụ. Các bậc mô hình là ứng viên cần kiểm tra qua phần dư.",
    ),
    "03_modeling.ipynb": (
        "Mô hình và đánh giá", "show_models",
        "| 1 | Nạp artifact | Chọn chế độ view hoặc train | notebook_views.py | Summary |\n"
        "| 2 | Chẩn đoán | Đọc burn-in và Ljung-Box | arima_sarima.py | Bảng mô hình |\n"
        "| 3 | Dự báo | So sánh MAE, RMSE và MAPE trên Test | plots.py | PNG dự báo |",
        "Ljung-Box ở hai lag hỗ trợ đánh giá tự tương quan phần dư. So sánh sai số trên cùng Test của từng dataset. AIC/BIC trên thang log có thang đo khác.",
    ),
}


def seasonal_difference_cells():
    """Return the AirPassengers seasonal-difference figure and its explanation."""
    return [
        nb.v4.new_markdown_cell(
            "## AirPassengers: ACF/PACF sau sai phân mùa vụ\n\n"
            "Trên Train, `d=0, D=1, s=12` tương ứng với `y[t] - y[t-12]`. "
            "Đối chiếu ACF/PACF với sai phân kết hợp ở biểu đồ trước. "
            "Ảnh được tạo bởi `scripts/plot_airpassengers_diff12.py`."
        ),
        nb.v4.new_code_cell(
            "from IPython.display import Image, display\n"
            "from src.evaluation.notebook_views import resolve_plot\n"
            'plot = resolve_plot(LAB_ROOT, ART_DIR, summary["run_id"], "airpassengers_acf_pacf_diff12.png")\n'
            "display(Image(filename=str(plot)))"
        ),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--only", choices=list(NOTEBOOKS))
    args = parser.parse_args()
    if args.execute and sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        # The selector policy avoids a native shutdown error in Windows notebook execution.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    for filename, (title, view, roadmap, note) in NOTEBOOKS.items():
        if args.only and filename != args.only:
            continue
        setup = (
            "import sys\n" + ROOT_SETUP +
            "sys.path.insert(0, str(LAB_ROOT))\n"
            f"from src.evaluation.notebook_views import load_notebook_artifacts, {view}\n"
            'MODE = "view"\nART_DIR, summary = load_notebook_artifacts(LAB_ROOT, MODE)\n'
            'print("Run", summary["run_id"])'
        )
        notebook = nb.v4.new_notebook(cells=[
            nb.v4.new_markdown_cell(f"# {title}\n\n| Bước | Giai đoạn | Nội dung chi tiết | Module src/ | Artifact đầu ra |\n|---|---|---|---|---|\n{roadmap}"),
            nb.v4.new_code_cell(setup),
            nb.v4.new_code_cell(
                f"{view}(ART_DIR, summary" +
                (", include_seasonal_plot=False)" if view == "show_features" else ")")
            ),
            nb.v4.new_markdown_cell(note),
        ], metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
        if filename == "02_feature_engineering.ipynb":
            notebook.cells[-1:-1] = seasonal_difference_cells()
        if args.execute:
            from nbclient import NotebookClient

            NotebookClient(notebook, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
        nb.write(notebook, ROOT / "notebooks" / filename)
        print("[INFO] Notebook", filename)


if __name__ == "__main__":
    main()
