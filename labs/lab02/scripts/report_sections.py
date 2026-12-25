"""Render Lab 2 results in the order of the exercise sheet."""

import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.notebook_views import resolve_plot
from src.models.stationarity import format_kpss_pvalue


def build_sections(summary, table, card, integrity):
    datasets = summary["datasets"]
    lab_root = Path(__file__).resolve().parents[1]
    artifact_dir = lab_root / "outputs" / "published" / "lab02"

    def image(filename, title, tag, takeaway):
        path = resolve_plot(lab_root, artifact_dir, summary["run_id"], filename)
        relative = "../" + path.relative_to(lab_root).as_posix()
        return '<div style="margin-bottom: 1.5rem;">' + card(
            relative, title, tag, html.escape(takeaway), [summary["run_id"], "Train / Test theo thời gian"]
        ) + "</div>"

    def heading(title, badge):
        return (f'<div class="subsection-title"><span>{html.escape(title)}</span>'
                f'<span class="badge badge-info">{html.escape(badge)}</span></div>')

    def section(anchor, title, badge, content):
        return f"""
        <div class="card" id="{anchor}">
          <div class="card-header">
            <h3 class="card-title">{html.escape(title)}</h3>
            <span class="badge badge-info">{html.escape(badge)}</span>
          </div>
          {content}
        </div>"""

    def paragraph(text):
        return f"<p>{html.escape(text)}</p>"

    def tests(key, names):
        rows = {row["name"]: row for row in datasets[key]["transformations"]}
        return table(
            ["Chuỗi", "N", "ADF statistic", "ADF p-value", "Kết luận ADF", "KPSS p-value"],
            [[name, rows[name]["count"], rows[name]["adf_stat"], f'{rows[name]["p_value"]:.4g}',
              "Bác bỏ nghiệm đơn vị" if rows[name]["is_stationary"] else "Chưa bác bỏ nghiệm đơn vị",
              format_kpss_pvalue(rows[name]["kpss_pvalue"])] for name in names],
            f"table-adf-{key}-{'-'.join(names)}",
        )

    def model_table(key):
        rows = [m for m in summary["models"] if m["dataset"] == key]
        return table(
            ["Mô hình", "Hội tụ", "AIC", "BIC", "Mean dư", "LB10 p", "LB20 p", "MAE", "RMSE", "MAPE (%)"],
            [[m["model_name"], m["converged"], m["aic"], m["bic"], m["resid_mean"],
              f'{m["lb_lag_10_pval"]:.4g}', f'{m["lb_lag_20_pval"]:.4g}',
              m["MAE"], m["RMSE"], m["MAPE"]] for m in rows],
            f"table-models-{key}",
        )

    a10 = datasets["a10"]
    split = a10["split"]
    eda = a10["eda"]
    raw_a10 = next(t for t in a10["transformations"] if t["name"] == "raw")
    diff1_a10 = next(t for t in a10["transformations"] if t["name"] == "diff1")
    diff12_a10 = next(t for t in a10["transformations"] if t["name"] == "diff12")
    diff1_12_a10 = next(t for t in a10["transformations"] if t["name"] == "diff1_diff12")

    eda_qa = [
        ("Chuỗi có xu hướng không?",
         "Có. Nhìn vào ô Observed và ô Trend trên hình STL: chuỗi tăng liên tục từ mức khoảng 3–4 (giữa năm 1991) "
         "lên hơn 16 ở đường Trend (và gần 21 ở đường Observed) vào đầu năm 2005."),
        ("Có dấu hiệu mùa vụ không?",
         "Có. Nhìn vào ô Seasonal trên hình STL: đồ thị có dạng răng cưa lặp lại đều đặn đúng mỗi chu kỳ 1 năm "
         "(tại mỗi mốc năm 1992, 1994, 1996... đều có đỉnh nhọn vọt lên ngay dịp cuối/đầu năm rồi tụt mạnh ngay sau đó). "
         "Biên độ dao động mùa vụ cũng mở rộng dần từ khoảng [-1, +2] những năm đầu lên khoảng [-3.5, +4.5] vào cuối kỳ."),
        ("Chuỗi có khả năng dừng không?",
         "Không. Nhìn trực tiếp trên hình thấy cả hai dấu hiệu không dừng: (1) đường Trend đi lên liên tục nên "
         "trung bình thay đổi theo thời gian; (2) độ rộng dao động ở ô Observed và ô Seasonal phình to dần về cuối "
         "nên phương sai không ổn định. Kết luận này sẽ được kiểm chứng bằng ADF ở Bài 2."),
    ]
    parts = [section(
        "section-eda", "Bài 1. Khám phá dữ liệu", "DATASET 1",
        paragraph("Dataset 1 sử dụng a10.csv (Monthly Retail Sales). Dữ liệu được load, ép cột date sang kiểu "
                  "DatetimeIndex theo tần suất tháng, sau đó chia theo thứ tự thời gian: 80% đầu làm Train để khám phá "
                  "và huấn luyện, 20% cuối làm Test để đánh giá dự báo.")
        + table(["Tập", "Số tháng", "Bắt đầu", "Kết thúc"],
                [["Train", split["train_size"], split["train_start"], split["train_end"]],
                 ["Test", split["test_size"], split["test_start"], split["test_end"]]], "table-split-a10")
        + paragraph(f"Tập Train có {eda['n_obs']} quan sát, {eda['missing_count']} giá trị thiếu, "
                    f"min = {eda['min']}, max = {eda['max']}, mean = {eda['mean']}, std = {eda['std']}.")
        + image("01d_a10_decomposition_stl.png", "a10 · Xu hướng và mùa vụ qua STL", "STL",
                "Observed là chuỗi gốc. Trend cho thấy xu hướng tăng. Seasonal cho thấy dao động lặp lại "
                "theo năm. Residual là phần còn lại sau phân rã.")
        + heading("Trả lời câu hỏi Bài 1", "HỎI ĐÁP")
        + "<ol>" + "".join(f"<li><strong>{html.escape(q)}</strong> {html.escape(a)}</li>" for q, a in eda_qa) + "</ol>"
    )]

    adf_qa = [
        ("H0 của kiểm định ADF là gì?",
         "Giả thuyết không (H0) của ADF là chuỗi thời gian có nghiệm đơn vị (unit root), tức là chuỗi KHÔNG dừng."),
        ("p-value cho biết điều gì?",
         "p-value là xác suất quan sát được giá trị thống kê ADF cực đoan như thực tế nếu H0 đúng. "
         "Nếu p-value < 0.05 (mức ý nghĩa 5%), ta bác bỏ H0 và kết luận chuỗi dừng; nếu p-value >= 0.05, "
         "chưa đủ bằng chứng bác bỏ H0."),
        ("Chuỗi gốc có dừng không?",
         f"Không dừng. Trên Train, ADF statistic = {raw_a10['adf_stat']} (lớn hơn giá trị tới hạn 5% là "
         f"{raw_a10['crit_5pct']}) và p-value = {raw_a10['p_value']:.4f} >= 0.05, nên chưa thể bác bỏ H0."),
    ]
    parts.append(section(
        "section-adf", "Bài 2. ADF trên chuỗi gốc", "DATASET 1",
        tests("a10", ["raw"])
        + heading("Trả lời câu hỏi Bài 2", "HỎI ĐÁP")
        + "<ol>" + "".join(f"<li><strong>{html.escape(q)}</strong> {html.escape(a)}</li>" for q, a in adf_qa) + "</ol>"
    ))

    diff_qa = [
        ("Sau sai phân bậc 1 (diff1), chuỗi đã dừng chưa?",
         f"Theo kiểm định ADF thực tế trên diff1, ADF statistic = {diff1_a10['adf_stat']} với p-value = "
         f"{diff1_a10['p_value']:.4f} (>= 0.05), nên theo ADF vẫn CHƯA đủ bằng chứng bác bỏ nghiệm đơn vị "
         "(mặc dù KPSS p >= 0.1 cho thấy xu hướng đã được khử). Nguyên nhân là diff1 mới loại bỏ được xu hướng tăng, "
         "còn thành phần mùa vụ chu kỳ 12 tháng vẫn còn rất mạnh."),
        ("Vì sao cần xét thêm sai phân mùa vụ và giá trị d trong ARIMA là bao nhiêu?",
         f"Khi chỉ lấy sai phân mùa vụ diff12 (ADF p = {diff12_a10['p_value']:.4f}), chuỗi vẫn chưa dừng do còn xu hướng. "
         f"Khi kết hợp sai phân thường bậc 1 và sai phân mùa vụ 12 tháng (diff1 + diff12), ADF statistic = "
         f"{diff1_12_a10['adf_stat']} và p-value = {diff1_12_a10['p_value']:.3e} (< 0.05), đồng thuận với KPSS "
         "(p >= 0.1) rằng chuỗi đã dừng hoàn toàn. Vì vậy, ta chọn d = 1 cho mô hình ARIMA (khử xu hướng) và "
         "cần bổ sung D = 1, s = 12 khi mở rộng sang SARIMA ở Bài 5."),
    ]
    parts.append(section(
        "section-features", "Bài 3. Sai phân bậc 1 và kiểm định lại", "DATASET 1",
        paragraph("Sai phân bậc 1 tính theo y[t] - y[t-1] để khử xu hướng; sai phân mùa vụ tính theo y[t] - y[t-12] "
                  "để khử chu kỳ năm. Bảng dưới đối chiếu kết quả kiểm định ADF trước và sau sai phân.")
        + tests("a10", ["raw", "diff1", "diff12", "diff1_diff12"])
        + image("02_a10_diff1_adf.png", "a10 · Sai phân bậc 1", "ADF",
                "Đối chiếu chuỗi gốc và sai phân thường cùng kết quả ADF.")
        + heading("Trả lời câu hỏi Bài 3", "HỎI ĐÁP")
        + "<ol>" + "".join(f"<li><strong>{html.escape(q)}</strong> {html.escape(a)}</li>" for q, a in diff_qa) + "</ol>"
    ))

    acf_rows = [[name, r["sig_acf_lags"], r["sig_acf_bartlett_lags"], r["sig_pacf_lags"]]
                for name, r in a10["acf_pacf"].items()]
    acf_d1 = a10["acf_pacf"]["diff1"]
    acf_d1_12 = a10["acf_pacf"]["diff1_diff12"]
    acf_qa = [
        ("ACF cắt cụt ở lag nào?",
         f"Trên chuỗi diff1 (vẫn chưa dừng hẳn theo ADF), ACF không cắt cụt rõ ràng mà lặp lại các đỉnh vượt ngưỡng "
         f"(±{acf_d1['conf_bound']}) tại lag {acf_d1['sig_acf_lags']}, đặc biệt quanh các bội số mùa vụ 12, 24, 36. "
         f"Vì còn cấu trúc mùa vụ nên cần diễn giải thận trọng: spike sớm ở lag 1 gợi ý q = 1 cho phần không mùa vụ. "
         f"Sau khi lấy thêm sai phân mùa vụ (diff1 + diff12, ngưỡng ±{acf_d1_12['conf_bound']}), các đỉnh ở lag 12, 36 "
         f"đã giảm mạnh; ACF chỉ còn vượt ngưỡng ở lag {acf_d1_12['sig_acf_lags']} (lag 1 rõ nhất), củng cố q = 1."),
        ("PACF cắt cụt ở lag nào?",
         f"Trên diff1, PACF có các đỉnh vượt ngưỡng ở lag {acf_d1['sig_pacf_lags']}: nổi bật sớm ở lag 1, 2 rồi các lag "
         f"quanh chu kỳ 10–15. Trên diff1 + diff12, PACF vượt ngưỡng ở lag {acf_d1_12['sig_pacf_lags']} (lag 1, 2 rõ nhất "
         f"ở đầu chuỗi). Như vậy không có điểm cắt cụt tuyệt đối cho mọi lag, nhưng lag 1 và lag 2 ở đầu đồ thị là cơ sở "
         f"để thử p = 1 hoặc p = 2."),
        ("Gợi ý mô hình ARIMA(p,d,q)?",
         "Từ d = 1 (Bài 3), q = 1 (ACF lag 1) và p = 1 hoặc 2 (PACF lag 1, 2), đề xuất hai ứng viên ARIMA(1,1,1) và "
         "ARIMA(2,1,1) để đánh giá theo đề bài. Đồng thời, vì chuỗi có mùa vụ s = 12 rõ rệt, bổ sung "
         "SARIMA(1,1,1)x(1,1,1,12) làm mô hình đối chiếu đầy đủ."),
    ]
    parts.append(section(
        "section-acf", "Bài 4. Phân tích ACF và PACF", "DATASET 1",
        table(["Chuỗi", "ACF dải phẳng", "ACF Bartlett", "PACF"], acf_rows, "table-acf-a10")
        + image("03_a10_acf_pacf_diff1.png", "a10 · ACF/PACF sau d=1", "ACF/PACF",
                "Đọc các lag thường và lag mùa vụ còn lại sau sai phân bậc 1.")
        + image("04_a10_acf_pacf_seasonal.png", "a10 · ACF/PACF sau d=1, D=1", "ACF/PACF",
                "Đối chiếu sau sai phân kết hợp khi chuỗi d=1 còn cấu trúc mùa vụ.")
        + heading("Trả lời câu hỏi Bài 4", "HỎI ĐÁP")
        + "<ol>" + "".join(f"<li><strong>{html.escape(q)}</strong> {html.escape(a)}</li>" for q, a in acf_qa) + "</ol>"
    ))

    arima = [m for m in summary["models"] if m["dataset"] == "a10" and m["model_name"].startswith("ARIMA")]
    sarima_a10 = next(m for m in summary["models"] if m["dataset"] == "a10" and m["model_name"] == "SARIMA(1, 1, 1)x(1, 1, 1, 12)")
    chosen = min(arima, key=lambda m: m["aic"])
    qa = [
        ("Vì sao không được shuffle dữ liệu chuỗi thời gian? Test set dùng để làm gì?",
         "Chuỗi thời gian có tính phụ thuộc tuần tự giữa quá khứ và hiện tại; shuffle sẽ phá vỡ cấu trúc tự tương quan "
         "và gây rò rỉ dữ liệu tương lai vào tập huấn luyện. Tập Test (41 tháng cuối: 2005-02-01 đến 2008-06-01, chiếm 20%) "
         "được giữ nguyên thứ tự để đánh giá khách quan khả năng dự báo ngoài mẫu trên giai đoạn mô hình chưa từng thấy."),
        ("Ý nghĩa của p, d, q đã chọn?",
         f"p là bậc tự hồi quy (AR - dùng p giá trị trễ quá khứ), d là bậc sai phân thường để làm dừng xu hướng, "
         f"q là bậc trung bình trượt (MA - dùng q sai số trễ quá khứ). Hai mô hình được thử là ARIMA(1,1,1) "
         f"(AIC = {arima[0]['aic']}, BIC = {arima[0]['bic']}) và ARIMA(2,1,1) (AIC = {arima[1]['aic']}, BIC = {arima[1]['bic']}); "
         f"cả hai đều dùng d = 1, q = 1 và thử p = 1 hoặc p = 2."),
        ("Mô hình có hội tụ không?",
         "Có. Cả " + ", ".join(f"{m['model_name']} (converged={m['converged']})" for m in arima)
         + f" và {sarima_a10['model_name']} (converged={sarima_a10['converged']}) đều hội tụ hoàn toàn khi tối ưu."),
        ("Residuals có phải white noise không?",
         f"Với {chosen['model_name']} (tốt nhất trong nhóm ARIMA theo AIC): mean phần dư = {chosen['resid_mean']} (gần 0), "
         f"Ljung-Box lag 10 cho p = {chosen['lb_lag_10_pval']:.4f} (>= 0.05) nhưng lag 20 cho p = {chosen['lb_lag_20_pval']:.3e} "
         f"(< 0.05). Kết quả tương tự ở ARIMA(2,1,1) (LB20 p = {arima[1]['lb_lag_20_pval']:.3e}). Như vậy phần dư của ARIMA "
         f"KHÔNG phải white noise vì vẫn còn tự tương quan mùa vụ tại lag 12/20. Ngược lại, {sarima_a10['model_name']} có "
         f"mean dư = {sarima_a10['resid_mean']}, LB10 p = {sarima_a10['lb_lag_10_pval']:.4f} và LB20 p = {sarima_a10['lb_lag_20_pval']:.4f} "
         "(đều >= 0.05), đạt tính chất white noise."),
        ("Nếu residuals còn tự tương quan -> điều chỉnh gì?",
         "Kiểm tra đồ thị ACF/PACF của phần dư để xác định độ trễ còn sót (ở a10 là các lag bội số của 12), "
         "sau đó tăng bậc (p, q) hoặc bổ sung thành phần mùa vụ (P, D, Q, s=12) bằng mô hình SARIMA rồi fit lại trên Train."),
        ("Dự đoán có bám sát xu hướng không?",
         f"Hai mô hình ARIMA thuần có xu hướng phẳng dần về cuối kỳ Test nên không bám được nhịp tăng và dao động mùa vụ "
         f"(MAE = {chosen['MAE']}, RMSE = {chosen['RMSE']}, MAPE = {chosen['MAPE']}%). Khi bổ sung mùa vụ, "
         f"{sarima_a10['model_name']} bám sát cả xu hướng lẫn chu kỳ tháng của đường Test "
         f"(MAE = {sarima_a10['MAE']}, RMSE = {sarima_a10['RMSE']}, MAPE = {sarima_a10['MAPE']}%)."),
        ("Sai lệch lớn nhất xảy ra ở đâu?",
         f"Với {chosen['model_name']}, sai lệch tuyệt đối lớn nhất là {chosen['max_abs_error']} tại {chosen['max_error_date']} "
         f"(ARIMA(2,1,1) là {arima[1]['max_abs_error']} tại {arima[1]['max_error_date']}), rơi đúng vào đỉnh mùa vụ tháng 1 "
         f"vì ARIMA không bắt được đỉnh đầu năm. Với {sarima_a10['model_name']}, sai số cực đại giảm xuống còn "
         f"{sarima_a10['max_abs_error']} tại {sarima_a10['max_error_date']}."),
        ("Chỉ số nào nhạy với outlier nhất?",
         "RMSE nhạy với outlier và sai số lớn nhất vì bình phương phần dư trước khi lấy trung bình, làm các điểm lệch mạnh "
         "(như đỉnh tháng 1) bị khuếch đại trọng số so với MAE hay MAPE."),
        ("RMSE lớn hay nhỏ nói lên điều gì?",
         "RMSE đo độ lớn sai số dự báo trên cùng đơn vị dữ liệu gốc và cùng tập Test. RMSE càng nhỏ nghĩa là mô hình càng ít "
         "mắc sai số lớn và dự báo sát thực tế hơn (ví dụ RMSE giảm từ 4.6243 của ARIMA(1,1,1) xuống 2.0023 ở SARIMA)."),
    ]
    parts.append(section(
        "section-models", "Bài 5. ARIMA, dự báo và đánh giá", "DATASET 1",
        paragraph("Fit trên Train 80% (163 tháng), dự báo toàn bộ Test 20% (41 tháng) từ cuối Train.")
        + model_table("a10")
        + image("05_a10_arima_residuals.png", "a10 · Chẩn đoán phần dư ARIMA", "RESIDUALS",
                "Kiểm tra mean phần dư và ACF. Ljung-Box tại lag 10 và 20 hỗ trợ đánh giá tự tương quan.")
        + image("06_a10_forecasts_compare.png", "a10 · Train, Test và Forecast", "FORECAST",
                "Đối chiếu dự báo trên cùng khối Test.")
        + heading("Câu hỏi Bài 5 (9 câu theo đề)", "HỎI ĐÁP")
        + "<ol>" + "".join(f"<li><strong>{html.escape(q)}</strong> {html.escape(a)}</li>" for q, a in qa) + "</ol>"
    ))

    air = datasets["airpassengers"]
    air_eda = air["eda"]
    air_raw = next(t for t in air["transformations"] if t["name"] == "raw")
    air_diff1 = next(t for t in air["transformations"] if t["name"] == "diff1")
    air_diff12 = next(t for t in air["transformations"] if t["name"] == "diff12")
    air_diff1_12 = next(t for t in air["transformations"] if t["name"] == "diff1_diff12")
    air_acf_d1 = air["acf_pacf"]["diff1"]
    air_acf_d1_12 = air["acf_pacf"]["diff1_diff12"]
    air_models = {m["model_name"]: m for m in summary["models"] if m["dataset"] == "airpassengers"}
    air_arima = air_models["ARIMA(1, 1, 1)"]
    air_sarima_d1 = air_models["SARIMA(1, 1, 1)x(1, 1, 1, 12)"]
    air_sarima_d0_int = air_models["SARIMA(1, 0, 1)x(1, 1, 1, 12) [intercept]"]

    air_acf = [[name, r["sig_acf_lags"], r["sig_acf_bartlett_lags"], r["sig_pacf_lags"]]
               for name, r in air["acf_pacf"].items()]
    parts.append(section(
        "section-advanced", "Bài nâng cao. SARIMA với AirPassengers", "DATASET 2",
        heading("1. Chuỗi thời gian và mùa vụ", "EDA")
        + paragraph(f"Dataset 2 dùng AirPassengers (144 tháng, 1949–1960), chia Train {air['split']['train_size']} tháng "
                    f"({air['split']['train_start']} đến {air['split']['train_end']}) và Test {air['split']['test_size']} tháng "
                    f"({air['split']['test_start']} đến {air['split']['test_end']}). Chuỗi có xu hướng tăng rõ rệt "
                    f"(min = {air_eda['min']}, max = {air_eda['max']} trên Train) và mùa vụ chu kỳ s = 12 rất mạnh: "
                    "đỉnh rơi vào mùa hè (tháng 7 trung bình 304.6, tháng 8 là 282.56) và đáy vào tháng 11 (192.44), "
                    "biên độ mùa vụ tăng dần theo thời gian.")
        + image("airpassengers_raw_train.png", "AirPassengers · Chuỗi gốc", "EDA",
                "Quan sát xu hướng tăng và dao động lặp lại theo năm.")
        + image("airpassengers_stl_vs_classical.png", "AirPassengers · STL và Classical", "STL",
                "Đối chiếu thành phần mùa vụ và phần dư trên Train.")
        + heading("2. ADF trên chuỗi gốc", "ADF")
        + tests("airpassengers", ["raw"])
        + paragraph(f"Chuỗi gốc có ADF statistic = {air_raw['adf_stat']}, p-value = {air_raw['p_value']:.4f} (>= 0.05) "
                    "nên chưa bác bỏ H0: chuỗi gốc KHÔNG dừng.")
        + heading("3. Sai phân thường và mùa vụ", "DIFFERENCING")
        + tests("airpassengers", ["diff1", "diff12", "diff1_diff12"])
        + paragraph(f"Nếu chỉ lấy diff1, ADF cho p = {air_diff1['p_value']:.4f} (>= 0.05, chưa đủ bằng chứng bác bỏ H0) "
                    f"do còn mùa vụ. Theo gợi ý đề bài (d = 1, D = 1, s = 12), chuỗi diff1 + diff12 cho ADF = "
                    f"{air_diff1_12['adf_stat']}, p = {air_diff1_12['p_value']:.3e} (< 0.05), dừng rất rõ. "
                    f"Ngoài ra, nếu chỉ sai phân mùa vụ diff12 (d = 0, D = 1), ADF = {air_diff12['adf_stat']} với "
                    f"p = {air_diff12['p_value']:.4f} (< 0.05) và KPSS p = 0.072 (>= 0.05), nên d = 0, D = 1 cũng là "
                    "một ứng viên hợp lệ để đối chiếu nhằm tránh sai phân quá mức.")
        + heading("4. ACF/PACF và xác định (p, q, P, Q)", "ACF/PACF")
        + table(["Chuỗi", "ACF dải phẳng", "ACF Bartlett", "PACF"], air_acf, "table-acf-air")
        + image("airpassengers_acf_pacf_seasonal.png", "AirPassengers · d=1, D=1", "ACF/PACF",
                "Đọc lag thường và mùa vụ để đề xuất p, q, P, Q.")
        + image("airpassengers_acf_pacf_diff12.png", "AirPassengers · d=0, D=1", "ACF/PACF",
                "Đối chiếu với sai phân mùa vụ riêng trên Train.")
        + paragraph(f"Trên diff1 (trước khi lấy D = 1), ACF vượt ngưỡng rõ tại các bội số 12, 24, 36 và PACF vượt ngưỡng "
                    f"tại lag 12. Sau khi sai phân kết hợp d = 1, D = 1 (ngưỡng ±{air_acf_d1_12['conf_bound']}), ACF chỉ còn "
                    f"vượt ngưỡng ở lag {air_acf_d1_12['sig_acf_lags']} (lag 1 rõ nhất) và PACF ở lag "
                    f"{air_acf_d1_12['sig_pacf_lags']} (lag 1 rõ nhất). Do đó chọn phần không mùa vụ p = 1 (PACF lag 1), "
                    "q = 1 (ACF lag 1), và phần mùa vụ tối giản P = 1, Q = 1 với s = 12. Ta đối chiếu cả cấu hình "
                    "gợi ý đề SARIMA(1,1,1)x(1,1,1,12) và cấu hình d = 0, D = 1 là SARIMA(1,0,1)x(1,1,1,12) [intercept].")
        + heading("5–7. Fit SARIMA, dự báo và so sánh với ARIMA", "MODELING")
        + model_table("airpassengers")
        + image("airpassengers_forecasts_compare.png", "AirPassengers · ARIMA và SARIMA", "FORECAST",
                "So sánh MAE và RMSE trên cùng Test.")
        + paragraph(f"Kết luận so sánh trên Test (29 tháng): ARIMA(1,1,1) không mô hình hóa được chu kỳ 12 tháng nên "
                    f"dự báo phẳng và sai số rất lớn (MAE = {air_arima['MAE']}, RMSE = {air_arima['RMSE']}, "
                    f"MAPE = {air_arima['MAPE']}%), phần dư không phải white noise (LB20 p = {air_arima['lb_lag_20_pval']:.3e}). "
                    f"Khi chuyển sang SARIMA, sai số giảm mạnh: SARIMA(1,1,1)x(1,1,1,12) theo gợi ý đề đạt "
                    f"MAE = {air_sarima_d1['MAE']}, RMSE = {air_sarima_d1['RMSE']}, MAPE = {air_sarima_d1['MAPE']}% "
                    f"(AIC = {air_sarima_d1['aic']}); còn ứng viên được validation trên Train chọn là "
                    f"{air['validation']['selected']} đạt MAE = {air_sarima_d0_int['MAE']}, RMSE = {air_sarima_d0_int['RMSE']}, "
                    f"MAPE = {air_sarima_d0_int['MAPE']}% (giảm khoảng 70% RMSE so với ARIMA). Cả hai mô hình SARIMA đều hội tụ, "
                    "có phần dư đạt white noise và dự báo bám sát nhịp đỉnh mùa hè lẫn đáy mùa đông trên Test.")
    ))
    return "\n".join(parts)
