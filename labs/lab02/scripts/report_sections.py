"""Lab 2 content for the original visual-first report template."""

import html
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.notebook_views import resolve_plot
from src.models.stationarity import format_kpss_pvalue
from src.models.exploration import explain_differencing


def build_sections(summary, table, card, integrity):
    datasets = summary["datasets"]
    lab_root = Path(__file__).resolve().parents[1]
    plots = "../outputs/published/lab02/plots"

    def run_image(filename, title, tag, takeaway):
        path = resolve_plot(lab_root, lab_root / "outputs" / "published" / "lab02",
                            summary["run_id"], filename)
        base = "../" + path.parent.relative_to(lab_root).as_posix()
        return image(path.name, title, tag, takeaway, ["AirPassengers · Train"], base=base)

    def image(filename, title, tag, takeaway, footer=None, base=plots):
        return (
            '<!-- report-image-start --><div style="margin-bottom: 1.5rem;">'
            + card(f"{base}/{filename}", title, tag, html.escape(takeaway), footer or [summary["run_id"]])
            + "</div><!-- report-image-end -->"
        )

    def heading(title, badge):
        return (f'<div class="subsection-title"><span>{html.escape(title)}</span>'
                f'<span class="badge badge-info">{html.escape(badge)}</span></div>')

    def section(anchor, title, badge, content):
        # Keep tables and explanations ahead of the image cards, as in the report template.
        image_pattern = r"<!-- report-image-start -->(.*?)<!-- report-image-end -->"
        image_cards = re.findall(image_pattern, content, flags=re.DOTALL)
        content = re.sub(image_pattern, "", content, flags=re.DOTALL) + "\n".join(image_cards)
        return f"""
        <div class="card" id="{anchor}">
          <div class="card-header">
            <h3 class="card-title">{html.escape(title)}</h3>
            <span class="badge badge-info">{html.escape(badge)}</span>
          </div>
          {content}
        </div>"""

    checklist = [
        ["Phần I - Bước 1", "Thứ tự thời gian và split", "Áp dụng", "80/20 theo từng dataset, không shuffle."],
        ["Phần I - Bước 2", "Rolling, tính dừng và sai phân", "Áp dụng", "Bảng ADF/KPSS và rolling 12 tháng trên Train."],
        ["Phần I - Bước 3", "Phân rã, ACF/PACF và lịch", "Áp dụng một phần", "Phân tích theo tháng. Hiệu ứng thứ trong tuần và ARCH/GARCH ngoài phạm vi."],
        ["Phần II - Bước 1", "Giá trị thiếu", "Kiểm toán", "Kiểm tra tần suất tháng và giá trị thiếu khi nạp dữ liệu."],
        ["Phần II - Bước 2", "Outlier và leakage", "Áp dụng", "IQR trên Train, giữ giá trị gốc để xem xét theo ngữ cảnh."],
        ["Phần II - Bước 3", "Mã hóa sin/cos", "Ngoài phạm vi", "Mô hình đơn biến không dùng biến lịch ngoại sinh."],
        ["Phần II - Bước 4", "Log và scaling", "Áp dụng một phần", "So sánh log trên Train. Mô hình không dùng scaler."],
        ["Phần II - Bước 5", "Lag và rolling", "Áp dụng một phần", "AR/MA xử lý cấu trúc trễ. Rolling dùng cho EDA."],
        ["Phần II - Bước 6", "Cửa sổ 3D và chọn đặc trưng", "Ngoài phạm vi", "Lab dùng ARIMA/SARIMA đơn biến."],
    ]
    parts = [section(
        "section-timeseries-audit", "Đối chiếu quy trình time series", "CHECKLIST",
        table(["Bước", "Nội dung", "Trạng thái", "Minh chứng"], checklist, "table-ts-checklist"),
    )]

    audits, pools, decomp_rows, eda_cards = [], [], [], []
    for key, label in (("a10", "Monthly Retail Sales"), ("airpassengers", "AirPassengers")):
        data = datasets[key]
        eda, split, out = data["eda"], data["split"], data["outliers"]
        audits.extend([
            {"item": f"{label} · Missing trên Train", "expected": "0", "actual": eda["missing_count"],
             "status": "Đã kiểm tra"},
            {"item": f"{label} · Split", "expected": "Theo thời gian",
             "actual": f"{split['train_end']} < {split['test_start']}", "status": "Đã kiểm tra"},
            {"item": f"{label} · IQR", "expected": "Trên Train",
             "actual": f"{out['count']} điểm được đánh dấu", "status": "Đã kiểm tra"},
        ])
        for pool in ("train", "test"):
            count = split[f"{pool}_size"]
            pools.append({"pool": f"{label} {pool}", "count": count, "dim": f"({count},)",
                          "dtype": "float64", "notes": f"{split[f'{pool}_start']} đến {split[f'{pool}_end']}"})
        for method, result in data["decomposition"].items():
            if method in ("stl", "classical_multiplicative", "classical_additive"):
                decomp_rows.append([label, method, result["resid_std"], result["resid_mae"],
                                    result["resid_acf1"], result["resid_acf12"]])
        eda_cards.append(image(f"eda_{key}_train.png", f"{label} · EDA trên Train", "EDA",
                               "Đọc xu hướng, rolling 12 tháng, phân phối và hiệu ứng theo tháng.",
                               [f"N={eda['n_obs']}", f"Mean={eda['mean']}", f"Std={eda['std']}"]))
        monthly = [[r["month"], r["count"], r["mean"], r["median"], r["std"]] for r in data["monthly"]]
        eda_cards.append(heading(f"{label} · Thống kê theo tháng", "TRAIN"))
        eda_cards.append(table(["Tháng", "N", "Mean", "Median", "Std"], monthly, f"table-monthly-{key}"))
    eda_cards.insert(0, integrity(audits, pools, "assert train.index.max() < test.index.min()"))
    eda_cards.insert(1, heading("So sánh phân rã STL và Classical", "DECOMPOSITION")
                     + table(["Dataset", "Phương pháp", "Residual Std", "Residual MAE", "ACF(1)", "ACF(12)"],
                             decomp_rows, "table-decomposition"))
    eda_cards.append(image("01f_a10_stl_vs_classical.png", "a10 · STL và Classical", "DECOMPOSITION",
                           "So sánh thành phần mùa vụ và phần dư trên Train."))
    eda_cards.append(run_image("airpassengers_stl_vs_classical.png", "AirPassengers · STL và Classical",
                               "DECOMPOSITION", "So sánh mùa vụ và phần dư trên cùng đơn vị gốc."))
    parts.append(section("section-eda", "1. Kiểm toán và khám phá dữ liệu", "STAGE 1", "".join(eda_cards)))

    features = [
        heading("Kiểm định ADF và KPSS trên Train", "STATIONARITY"),
        "<p>KPSS dùng giới hạn bảng tra. Ký hiệu ≤0.01 và ≥0.1 biểu thị giới hạn p-value. "
        "Ảnh của run v15 giữ nhãn gốc.</p>",
    ]
    for key, label in (("a10", "a10"), ("airpassengers", "AirPassengers")):
        data = datasets[key]
        rows = [[r["name"], r["count"], r["std"], r["adf_stat"], f"{r['p_value']:.4g}",
                 r["kpss_stat"], format_kpss_pvalue(r["kpss_pvalue"])] for r in data["transformations"]]
        features.append(heading(label, "FEATURE ENGINEERING"))
        features.append(table(["Biến đổi", "N", "Std", "ADF", "ADF p", "KPSS", "KPSS p"],
                              rows, f"table-transform-{key}"))
        features.append(image(f"features_{key}_train.png", f"{label} · So sánh phép biến đổi", "DIFFERENCING",
                              explain_differencing(data)))
        if key == "a10":
            features.extend([
                image("02_a10_diff1_adf.png", "a10 · Sai phân d=1", "DIFF",
                      "Đối chiếu chuỗi gốc và sai phân thường."),
                image("02b_a10_diff_seasonal_adf.png", "a10 · Sai phân kết hợp", "SEASONAL",
                      "So sánh sai phân thường với sai phân kết hợp d=1, D=1, s=12."),
                image("02c_a10_log_stabilization.png", "a10 · Log và sai phân log", "LOG",
                      "Log thay đổi thang đo và có thể giảm biên độ theo mức chuỗi."),
                image("03_a10_acf_pacf_diff1.png", "a10 · ACF/PACF sau d=1", "ACF/PACF",
                      "ACF còn đỉnh tại các lag mùa vụ. Các đỉnh gợi ý xem xét mùa vụ."),
                image("04_a10_acf_pacf_seasonal.png", "a10 · ACF/PACF sau d=1, D=1", "ACF/PACF",
                      "Đọc các lag thường và mùa vụ để đề xuất bậc AR/MA."),
            ])
        else:
            features.append(image("airpassengers_acf_pacf_seasonal.png", "AirPassengers · ACF/PACF sau d=1, D=1",
                                  "ACF/PACF", "Đối chiếu tương quan còn lại sau sai phân kết hợp."))
            features.append(run_image(
                "airpassengers_acf_pacf_diff12.png", "AirPassengers · ACF/PACF sau d=0, D=1",
                "ACF/PACF", "Sai phân mùa vụ y[t] - y[t-12] trên Train. Đối chiếu với sai phân kết hợp ở trên.",
            ))
        acf_rows = [[name, r["sig_acf_lags"], r["sig_acf_bartlett_lags"], r["sig_pacf_lags"]]
                    for name, r in data["acf_pacf"].items()]
        features.append(table(["Chuỗi", "ACF dải phẳng", "ACF Bartlett", "PACF"], acf_rows, f"table-acf-{key}"))
        features.append(f"<p>{html.escape(explain_differencing(data))}</p>")
    parts.append(section("section-features", "2. Feature Engineering", "STAGE 2", "".join(features)))

    models = "".join([
        image("05_a10_arima_residuals.png", "a10 · Phần dư ARIMA", "RESIDUALS",
              "Xem chuỗi phần dư, ACF, phân phối và Q-Q plot."),
        image("05b_a10_sarima_residuals.png", "a10 · Phần dư SARIMA", "RESIDUALS",
              "Đối chiếu Ljung-Box tại lag 10 và 20 trong bảng đánh giá."),
        image("06_a10_forecasts_compare.png", "a10 · So sánh dự báo", "FORECAST",
              "Dự báo toàn bộ Test từ cuối Train."),
        image("06b_a10_model_metrics_compare.png", "a10 · So sánh chỉ số", "METRICS",
              "Đọc sai số dự báo trên cùng tập Test."),
        image("airpassengers_forecasts_compare.png", "AirPassengers · So sánh dự báo", "FORECAST",
              "Đối chiếu các ứng viên đã định trước trên cùng holdout."),
    ])
    for key, label in (("a10", "a10"), ("airpassengers", "AirPassengers")):
        validation = datasets[key].get("validation")
        if not validation:
            continue
        ranking = [[r["name"], r["eligible"], r["mean_RMSE"], r["mean_MAE"], r["mean_MAPE"]]
                   for r in validation["ranking"]]
        models += heading(f"{label} · Validation trên Train", "VALIDATION")
        models += table(["Ứng viên", "Đủ điều kiện", "RMSE", "MAE", "MAPE (%)"], ranking, f"table-validation-{key}")
        models += f"<p>Ứng viên theo validation: {html.escape(validation['selected'])}. " \
                  f"Hội tụ trên toàn Train: {validation['selected_fit_converged']}.</p>"
        diagnostics = validation["selected_diagnostics"]
        models += table(
            ["Chỉ số phần dư", "Giá trị"],
            [["Ljung-Box lag 10", f"{diagnostics.get('lb_lag_10_pval', 0):.4g}"],
             ["Ljung-Box lag 20", f"{diagnostics.get('lb_lag_20_pval', 0):.4g}"],
             ["ACF vượt dải", diagnostics["resid_sig_acf_lags"]],
             ["Burn-in", diagnostics["burn_in"]]], f"table-residual-{key}",
        )
        holdouts = [["Ứng viên validation", validation["selected_holdout"]],
                    ["Seasonal naive", validation["seasonal_naive_holdout"]]]
        models += table(
            ["Test", "RMSE", "MAE", "MAPE (%)"],
            [[name, r["RMSE"], r["MAE"], r["MAPE"]] for name, r in holdouts],
            f"table-holdout-{key}",
        )
        models += image(f"validation_{key}.png", f"{label} · RMSE validation", "VALIDATION",
                        "Trung bình ba cửa sổ 12 tháng. Chỉ xếp ứng viên hội tụ ở cả ba cửa sổ. "
                        "Horizon này ngắn hơn khối Test.")
        models += image(f"residuals_{key}_selected.png", f"{label} · Phần dư ứng viên validation", "RESIDUALS",
                        "Đọc ACF, Ljung-Box, phân phối và Q-Q của ứng viên được chọn trên Train.")
    parts.append(section("section-models", "3. Modeling và chẩn đoán phần dư", "STAGE 3", models))
    rows = [[m["dataset"], m["model_name"], m["aic"], m["bic"], m["MAE"], m["RMSE"], m["MAPE"],
             f"{m['lb_lag_10_pval']:.4g}", f"{m['lb_lag_20_pval']:.4g}", m["is_white_noise"]]
            for m in summary["models"]]
    parts.append(section("section-evaluation", "4. Kết quả trên Test 20%", "EVALUATED",
                         table(["Dataset", "Mô hình", "AIC", "BIC", "MAE", "RMSE", "MAPE (%)",
                                "LB10 p", "LB20 p", "Cờ LB"], rows, "table-models")
                         + "<p>Cờ LB yêu cầu cả hai p-value đạt 0.05. AIC/BIC khác thang đo cần được diễn giải thận trọng. "
                           "Test đã được xem ở v14, nên kết quả này mang tính đối chiếu lịch sử.</p>"))
    qa = [
        ("Vì sao chia theo thời gian?", "Giữ thứ tự quan sát để mô phỏng dự báo từ quá khứ."),
        ("ADF kiểm tra gì?", "Giả thuyết gốc là có nghiệm đơn vị."),
        ("KPSS kiểm tra gì?", "Giả thuyết gốc là tính dừng theo dạng hồi quy đã chọn."),
        ("Vì sao xét s=12?", "Dữ liệu theo tháng có chu kỳ lịch một năm."),
        ("Có thể xác định D chỉ bằng ADF?", "Cần xem cấu trúc mùa vụ và so sánh các ứng viên trên Train."),
        ("ACF/PACF dùng làm gì?", "Gợi ý các bậc AR và MA để kiểm tra bằng phần dư."),
        ("Đọc Ljung-Box thế nào?", "P-value nhỏ cho thấy bằng chứng tự tương quan ở các lag được kiểm tra."),
        ("RMSE phản ánh gì?", "Căn trung bình bình phương sai số, nhạy với sai số lớn."),
        ("Test dùng khi nào?", "Đánh giá các ứng viên đã định trước. Tinh chỉnh tiếp cần validation theo thời gian."),
    ]
    parts.append(section("section-qa", "5. Câu hỏi và đối chiếu", "QA",
                         "<ol>" + "".join(f"<li><strong>{html.escape(q)}</strong> {html.escape(a)}</li>" for q, a in qa)
                         + '</ol><p><a href="#section-timeseries-audit">Quay lại bảng đối chiếu</a></p>'))
    return "\n".join(parts)
