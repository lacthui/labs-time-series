"""Generate full-screen Vietnamese HTML report for Lab 2 from published artifacts."""

import json
from pathlib import Path


def main() -> None:
    lab_root = Path(__file__).resolve().parent.parent
    pub_dir = lab_root / "outputs" / "published" / "lab02"
    s = json.loads((pub_dir / "metrics" / "summary.json").read_text(encoding="utf-8"))

    adf_rows = ""
    for r in [s["adf_raw"], s["adf_diff1"], s["adf_diff1_seasonal12"]]:
        badge = (
            '<span class="px-2 py-0.5 rounded bg-emerald-100 text-emerald-800 font-semibold">Đạt dừng</span>'
            if r["is_stationary"]
            else '<span class="px-2 py-0.5 rounded bg-rose-100 text-rose-800 font-semibold">Không dừng</span>'
        )
        adf_rows += (
            f'<tr><td class="py-3 px-4 font-semibold">{r["name"]}</td>'
            f'<td class="py-3 px-4 font-mono">{r["adf_stat"]}</td>'
            f'<td class="py-3 px-4 font-mono">{r["p_value_rounded"]}</td>'
            f'<td class="py-3 px-4 font-mono">{r["crit_5pct"]}</td>'
            f'<td class="py-3 px-4">{badge}</td></tr>'
        )

    model_rows = ""
    for m in s["models"]:
        wn = "Có" if m["is_white_noise_lb10"] else "Không"
        model_rows += (
            f'<tr><td class="py-3 px-4 font-bold text-[#0F4C5C]">{m["model_name"]}</td>'
            f'<td class="py-3 px-3 font-mono">{m["aic"]}</td>'
            f'<td class="py-3 px-3 font-mono">{m["bic"]}</td>'
            f'<td class="py-3 px-3 font-mono">{m["MAE"]}</td>'
            f'<td class="py-3 px-3 font-mono">{m["RMSE"]}</td>'
            f'<td class="py-3 px-3 font-mono">{m["MAPE"]}%</td>'
            f'<td class="py-3 px-3 font-mono">{m["lb_lag_10_pval"]} / {m["lb_lag_20_pval"]} ({wn})</td></tr>'
        )

    def card_img(img_name: str, title: str, desc: str) -> str:
        src = f"../outputs/published/lab02/plots/{img_name}"
        return f"""
        <div class="bg-white border border-stone-200 rounded-2xl p-5 shadow-sm flex flex-col justify-between">
          <div>
            <div class="relative group cursor-pointer" onclick="openZoom('{src}', '{title}')">
              <img src="{src}" alt="{title}" class="w-full rounded-xl border border-stone-100">
              <span class="absolute bottom-2 right-2 bg-stone-900/80 text-white text-xs px-2.5 py-1 rounded-lg">Phóng to [Zoom]</span>
            </div>
            <h3 class="text-lg font-bold text-stone-900 mt-4">{title}</h3>
            <p class="text-sm text-stone-600 mt-1">{desc}</p>
          </div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Lab 2: Kiểm định ADF &amp; ARIMA / SARIMA (a10.csv)</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <link href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
  <style>
    body {{ font-family: 'Be Vietnam Pro', sans-serif; background: #F8FAFC; color: #0F172A; }}
    .font-mono {{ font-family: 'JetBrains Mono', monospace; }}
  </style>
</head>
<body class="p-4 sm:p-8">
  <div class="max-w-[1440px] mx-auto space-y-8">
    <header class="bg-white border border-stone-200 rounded-2xl p-6 shadow-sm flex flex-wrap items-center justify-between gap-4">
      <div>
        <div class="text-xs font-bold uppercase tracking-wider text-[#D95D39]">Báo cáo Thực hành Lab 2 • Run: {s['run_id']}</div>
        <h1 class="text-2xl sm:text-3xl font-extrabold text-stone-900 mt-1">Kiểm định ADF &amp; Mô hình ARIMA / SARIMA — Monthly Retail Sales (a10.csv)</h1>
        <p class="text-sm text-stone-600 mt-1">Quan sát: N={s['eda']['n_obs']} tháng ({s['eda']['start_date']} đến {s['eda']['end_date']}) | Train: {s['split']['train_size']} (80%) | Test: {s['split']['test_size']} (20%, không shuffle)</p>
      </div>
      <div class="flex gap-3 text-xs font-semibold">
        <span class="px-3 py-1.5 rounded-lg bg-[#0F4C5C] text-white">Missing: {s['eda']['missing_count']}</span>
        <span class="px-3 py-1.5 rounded-lg bg-orange-50 text-[#D95D39] border border-orange-200">Mean: {s['eda']['mean']} | Std: {s['eda']['std']}</span>
      </div>
    </header>

    <section class="space-y-4">
      <h2 class="text-xl font-bold text-[#0F4C5C]">1. Bài 1 – 3: Khám phá dữ liệu, Kiểm định ADF &amp; Sai phân</h2>
      <div class="bg-white border border-stone-200 rounded-2xl overflow-hidden shadow-sm">
        <table class="w-full text-left text-sm">
          <thead class="bg-stone-100 text-stone-700 uppercase text-xs">
            <tr><th class="py-3 px-4">Chuỗi kiểm định</th><th class="py-3 px-4">ADF Statistic</th><th class="py-3 px-4">p-value</th><th class="py-3 px-4">Critical 5%</th><th class="py-3 px-4">Kết luận</th></tr>
          </thead>
          <tbody class="divide-y divide-stone-200">{adf_rows}</tbody>
        </table>
      </div>
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {card_img('01_a10_overview.png', 'Bài 1: Tổng quan chuỗi Retail Sales (a10.csv)', 'Chuỗi có xu hướng tăng rõ rệt và biên độ mùa vụ 12 tháng mở rộng theo thời gian -> Không dừng.')}
        {card_img('02_a10_diff1_adf.png', 'Bài 2 &amp; 3: Chuỗi gốc vs Sai phân bậc 1 (d=1)', 'Sai phân bậc 1 khử được trend nhưng p-value=0.428 vẫn chưa dừng hoàn toàn do còn mùa vụ s=12; khi thêm D=1 (s=12) ADF đạt -8.788 (p=0.0).')}
      </div>
    </section>

    <section class="space-y-4">
      <h2 class="text-xl font-bold text-[#0F4C5C]">2. Bài 4: Phân tích ACF &amp; PACF để chọn (p, d, q)</h2>
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {card_img('03_a10_acf_pacf_diff1.png', 'ACF &amp; PACF sau sai phân bậc 1 (d=1)', 'ACF/PACF vượt ngưỡng mạnh tại lag 1, 2 và các bội số 12 (11, 12, 13, 24, 36) -> Đề xuất ARIMA(1,1,1), ARIMA(2,1,1) và nâng cấp SARIMA(1,1,1)x(1,1,1,12).')}
        {card_img('04_a10_acf_pacf_seasonal.png', 'ACF &amp; PACF sau sai phân thường + mùa vụ (d=1, D=1, s=12)', 'Sau khi khử cả trend lẫn mùa vụ s=12, chuỗi đạt tính dừng rất mạnh, các gai mùa vụ tại lag 24, 36 biến mất.')}
      </div>
    </section>

    <section class="space-y-4">
      <h2 class="text-xl font-bold text-[#0F4C5C]">3. Bài 5: Đánh giá Mô hình ARIMA / SARIMA &amp; Chẩn đoán Phần dư</h2>
      <div class="bg-white border border-stone-200 rounded-2xl overflow-hidden shadow-sm">
        <table class="w-full text-left text-sm">
          <thead class="bg-stone-100 text-stone-700 uppercase text-xs">
            <tr><th class="py-3 px-4">Mô hình</th><th class="py-3 px-3">AIC</th><th class="py-3 px-3">BIC</th><th class="py-3 px-3">MAE</th><th class="py-3 px-3">RMSE</th><th class="py-3 px-3">MAPE</th><th class="py-3 px-3">Ljung-Box p (Lag 10 / 20)</th></tr>
          </thead>
          <tbody class="divide-y divide-stone-200">{model_rows}</tbody>
        </table>
      </div>
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {card_img('05_a10_arima_residuals.png', 'Chẩn đoán phần dư ARIMA(1,1,1)', 'Mean=0.318, Ljung-Box lag 20 p=0.0 -> Phần dư vẫn còn tự tương quan mùa vụ.')}
        {card_img('05b_a10_sarima_residuals.png', 'Chẩn đoán phần dư SARIMA(1,1,1)x(1,1,1,12)', 'Mean=0.056 gần 0, Ljung-Box p=0.071 (lag 10) và 0.492 (lag 20) -> Đạt White Noise.')}
      </div>
      <div class="grid grid-cols-1 gap-6">
        {card_img('06_a10_forecasts_compare.png', 'So sánh Dự báo Train / Test / Forecast (a10.csv)', 'SARIMA bám sát các đỉnh/đáy mùa vụ trên tập Test (RMSE giảm từ 4.62 xuống 1.95; MAPE giảm từ 18.04% xuống 8.69%).')}
      </div>
    </section>

    <section class="bg-white border border-stone-200 rounded-2xl p-6 shadow-sm space-y-3">
      <h2 class="text-xl font-bold text-[#0F4C5C]">4. Tổng hợp Trả lời 9 Câu hỏi Bài 5</h2>
      <ol class="list-decimal pl-5 space-y-2 text-sm text-stone-700">
        <li><strong>Không shuffle &amp; Vai trò Test set:</strong> Shuffle làm vỡ cấu trúc phụ thuộc thời gian và gây rò rỉ tương lai. Test set (20% cuối) mô phỏng dữ liệu chưa từng thấy để đo năng lực dự báo thật.</li>
        <li><strong>Ý nghĩa p, d, q:</strong> p (bậc tự hồi quy AR), d (số lần sai phân để dừng), q (bậc trung bình trượt MA của sai số quá khứ).</li>
        <li><strong>Hội tụ:</strong> Cả 3 mô hình đều hội tụ (<code>converged = True</code>).</li>
        <li><strong>Residuals có phải White Noise?</strong> Với ARIMA thuần, phần dư còn tự tương quan ở lag mùa vụ (Ljung-Box lag 20 p=0.0); sau khi chuyển sang SARIMA (s=12), phần dư đạt White Noise (p=0.492).</li>
        <li><strong>Nếu residuals còn tự tương quan:</strong> Tăng p/q hoặc bổ sung thành phần mùa vụ (P, D, Q, s) như ta đã làm với SARIMA.</li>
        <li><strong>Bám sát xu hướng không?</strong> ARIMA chỉ bám được xu hướng tuyến tính tăng dần; SARIMA bám sát cả xu hướng lẫn dao động mùa vụ.</li>
        <li><strong>Sai lệch lớn nhất ở đâu?</strong> ARIMA sai lệch lớn nhất ({s['models'][0]['max_abs_error']}) tại {s['models'][0]['max_error_date']} (đỉnh mùa vụ tháng 1); SARIMA giảm đỉnh sai lệch xuống còn {s['models'][2]['max_abs_error']}.</li>
        <li><strong>Chỉ số nhạy outlier nhất:</strong> <strong>RMSE</strong> vì bình phương sai số trước khi lấy trung bình.</li>
        <li><strong>Ý nghĩa RMSE lớn/nhỏ:</strong> RMSE càng nhỏ chứng tỏ mô hình dự báo càng sát và ít gặp sai số cực đoan lớn.</li>
      </ol>
    </section>
  </div>

  <div id="zoom-modal" class="hidden fixed inset-0 bg-black/80 z-50 flex items-center justify-center p-4" onclick="this.classList.add('hidden')">
    <div class="max-w-6xl w-full bg-white rounded-2xl p-4 space-y-2" onclick="event.stopPropagation()">
      <div class="flex justify-between items-center">
        <h3 id="zoom-title" class="font-bold text-stone-900"></h3>
        <button onclick="document.getElementById('zoom-modal').classList.add('hidden')" class="px-3 py-1 bg-stone-100 rounded-lg text-sm font-bold">Đóng</button>
      </div>
      <img id="zoom-img" src="" class="w-full max-h-[80vh] object-contain rounded-xl">
    </div>
  </div>
  <script>
    function openZoom(src, title) {{
      document.getElementById('zoom-img').src = src;
      document.getElementById('zoom-title').textContent = title;
      document.getElementById('zoom-modal').classList.remove('hidden');
    }}
  </script>
</body>
</html>"""

    (lab_root / "report" / "index.html").write_text(html, encoding="utf-8")
    print("[PASS] Generated report/index.html")


if __name__ == "__main__":
    main()
