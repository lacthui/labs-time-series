"""Refresh the Lab 2 walkthrough from the published run."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.exploration import explain_differencing


def main() -> None:
    summary = json.loads(
        (ROOT / "outputs/published/lab02/metrics/summary.json").read_text(encoding="utf-8")
    )
    path = ROOT / "docs/walkthrough.md"
    spec = path.read_text(encoding="utf-8").split("## Section 2:")[0].rstrip()
    lines = [
        spec, "", "## Section 2: Kết quả P2", "",
        f"Nguồn số liệu là run `{summary['run_id']}` trong "
        f"`outputs/runs/{summary['run_id']}/metrics/summary.json`.", "",
    ]
    for key, title in (("a10", "a10"), ("airpassengers", "AirPassengers")):
        data = summary["datasets"][key]
        eda = data["eda"]
        outliers = data["outliers"]
        lines.extend([
            f"### {title} — EDA trên Train", "",
            f"Train có {eda['n_obs']} tháng từ {eda['start_date']} đến {eda['end_date']}. "
            f"Trung bình {eda['mean']}, độ lệch chuẩn {eda['std']}, "
            f"trung vị {eda['median']}. Trung bình trượt 12 tháng cuối là "
            f"{eda['last_rolling_mean']}.", "",
            f"IQR đánh dấu {outliers['count']} điểm ngoài khoảng "
            f"[{outliers['lower_bound']}, {outliers['upper_bound']}]. "
            "Các điểm được giữ nguyên để tránh làm biến dạng chuỗi. "
            "Đối chiếu trung vị theo tháng chỉ cung cấp ngữ cảnh vì xu hướng cũng có thể ảnh hưởng.", "",
        ])
        for item in outliers["monthly_context"]:
            lines.append(
                f"- {item['date']}: giá trị {item['value']}, "
                f"trung vị cùng tháng trên Train {item['month_median']}."
            )
        lines.extend(["", "Thống kê theo tháng", "",
                      "| Tháng | Số điểm | Mean | Median | Std |",
                      "|---:|---:|---:|---:|---:|"])
        for row in data["monthly"]:
            lines.append(f"| {row['month']} | {row['count']:g} | {row['mean']} | "
                         f"{row['median']} | {row['std']} |")
        lines.extend(["", "So sánh phân rã trên thang gốc", "",
                      "| Phương pháp | Residual Std | Residual MAE | ACF(12) |",
                      "|---|---:|---:|---:|"])
        for name in ("stl", "classical_multiplicative", "classical_additive"):
            row = data["decomposition"][name]
            lines.append(f"| {name} | {row['resid_std']} | {row['resid_mae']} | {row['resid_acf12']} |")
        lines.extend(["", "### Feature Engineering", "",
                      "| Biến đổi | Số điểm | Std | ADF p | KPSS p |",
                      "|---|---:|---:|---:|---:|"])
        for row in data["transformations"]:
            lines.append(f"| {row['name']} | {row['count']} | {row['std']:.4f} | "
                         f"{row['p_value']:.4g} | {row['kpss_pvalue']:.4g} |")
        lines.extend(["", "ADF có giả thuyết gốc là có nghiệm đơn vị. "
                      "KPSS có giả thuyết gốc là tính dừng. "
                      "P-value KPSS có thể chạm biên bảng tra 0.01 hoặc 0.1.", ""])
        lines.extend(f"- {decision}" for decision in data["decisions"])
        lines.extend(["", explain_differencing(data)])
        lines.extend(["", "| Chuỗi | ACF vượt dải Bartlett | PACF vượt dải |",
                      "|---|---|---|"])
        for name, row in data["acf_pacf"].items():
            lines.append(f"| {name} | {row['sig_acf_bartlett_lags']} | {row['sig_pacf_lags']} |")
        if key == "a10":
            lines.extend(["", "![ACF/PACF a10 sau d=1](../outputs/published/lab02/plots/03_a10_acf_pacf_diff1.png)",
                          "", "![ACF/PACF a10 sau sai phân kết hợp](../outputs/published/lab02/plots/04_a10_acf_pacf_seasonal.png)"])
        else:
            lines.extend(["", "![ACF/PACF AirPassengers sau sai phân kết hợp](../outputs/published/lab02/plots/airpassengers_acf_pacf_seasonal.png)"])
        lines.append("")
    lines.extend(["## Section 3: Kiểm chứng dự báo", "",
                  "Các ứng viên được fit trên Train. Sai số dưới đây dùng dự báo fixed-origin "
                  "trên Test. Các p-value Ljung-Box đã hiệu chỉnh bậc tự do.", "",
                  "| Dataset | Mô hình | MAE | RMSE | MAPE (%) | LB10 p | LB20 p | Hội tụ |",
                  "|---|---|---:|---:|---:|---:|---:|---|"])
    for row in summary["models"]:
        lines.append(
            f"| {row['dataset']} | {row['model_name']} | {row['MAE']} | {row['RMSE']} | "
            f"{row['MAPE']} | {row['lb_lag_10_pval']:.4g} | {row['lb_lag_20_pval']:.4g} | "
            f"{row['converged']} |"
        )
    for key, data in summary["datasets"].items():
        validation = data.get("validation")
        if not validation:
            continue
        lines.extend(["", f"### {key} — Validation trên Train", "",
                      f"Ứng viên theo RMSE trung bình là `{validation['selected']}`. "
                      f"Hội tụ khi fit toàn Train: {validation['selected_fit_converged']}.", "",
                      "| Ứng viên | Đủ điều kiện | RMSE | MAE | MAPE (%) |",
                      "|---|---|---:|---:|---:|"])
        for row in validation["ranking"]:
            lines.append(f"| {row['name']} | {row['eligible']} | {row['mean_RMSE']} | "
                         f"{row['mean_MAE']} | {row['mean_MAPE']} |")
        lines.extend(["", f"Test của ứng viên được chọn {validation['selected_holdout']}. "
                      f"Seasonal naive {validation['seasonal_naive_holdout']}.", "",
                      f"![Validation {key}](../outputs/published/lab02/plots/validation_{key}.png)", "",
                      f"![Phần dư {key}](../outputs/published/lab02/plots/residuals_{key}_selected.png)"])
    lines.extend(["", "Kết quả holdout mô tả hiệu quả của các ứng viên định trước. "
                  "Cờ white noise yêu cầu cả hai lag 10 và 20 có p >= 0.05. "
                  "AIC/BIC khác thang biến đổi không so sánh trực tiếp. "
                  "Test đã được xem ở v14 nên kết quả mới mang tính đối chiếu lịch sử.", "",
                  "## Tái lập", "",
                  "Chạy `python scripts/reproduce_results.py --run-id <run_id_moi>` từ thư mục lab. "
                  "Chọn run trong `config/publication.json`, chạy `python scripts/publish_artifacts.py`, "
                  "`python scripts/generate_html_report.py` và "
                  "`python scripts/sync_notebooks.py --execute`. "
                  "Chạy `python scripts/update_walkthrough.py` để cập nhật tài liệu này.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
