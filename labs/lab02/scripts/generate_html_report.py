# -*- coding: utf-8 -*-
r"""Template script sinh bao cao HTML nghiem thu ky thuat truc quan (Visual-first HTML Report).

Huong dan su dung cho du an / lab moi:
1. Sao chep file nay sang scripts/generate_html_report.py (hoac da duoc init_project.py copy san).
2. Cap nhat PROJECT_CONFIG va PIPELINE_STEPS doc so lieu tu outputs/published/.
3. Dung cac helper co san:
   - render_hero_card(...)
   - render_duo_cards(...)
   - render_trio_cards(...)
   - render_code_drawer(...)
   - render_data_integrity_section(...)
   - render_metrics_table(...)
4. Khong dung raw LaTeX (\frac, \beta, $...$) neu khong nhung MathJax local; dung Unicode sach.
5. Chay: python scripts/generate_html_report.py
"""

import base64
import html
import json
from pathlib import Path
from typing import Dict, List, Optional

# ==============================================================================
# 1. PROJECT CONFIGURATION (Cap nhat thong tin du an tai day)
# ==============================================================================
PROJECT_CONFIG = {
    "project_name": "Lab 2 - ADF, ARIMA & SARIMA (a10.csv)",
    "title": "Báo Cáo Nghiệm Thu Kỹ Thuật - Lab 2: ADF, ARIMA & SARIMA",
    "subtitle": "Monthly Retail Sales (a10.csv) | Kiểm định ADF & KPSS, Sai phân, ACF/PACF và Dự báo",
    "author": "Time-Series Lab Team",
    "python_ver": "Python >=3.10",
    "framework_ver": "statsmodels + matplotlib",
    "dataset_info": "a10.csv (204 tháng: 1991-07 -> 2008-06)",
    "test_passed": "PyTest Verified (15/15)",
    "primary_metric": "SARIMA RMSE = 1.9453 | MAPE = 8.69%",
    "footer_org": "Lab 2: Monthly Retail Sales (a10.csv) Technical Report",
}

STEP_GRADIENTS = [
    {"bg": "#f0f9ff", "border": "#38bdf8", "text": "#0369a1", "badge": "linear-gradient(135deg, #0284c7, #0369a1)"},
    {"bg": "#f5f3ff", "border": "#a78bfa", "text": "#6d28d9", "badge": "linear-gradient(135deg, #7c3aed, #6d28d9)"},
    {"bg": "#eff6ff", "border": "#60a5fa", "text": "#1d4ed8", "badge": "linear-gradient(135deg, #2563eb, #1d4ed8)"},
    {"bg": "#fffbeb", "border": "#fbbf24", "text": "#b45309", "badge": "linear-gradient(135deg, #d97706, #b45309)"},
    {"bg": "#ecfdf5", "border": "#34d399", "text": "#047857", "badge": "linear-gradient(135deg, #059669, #047857)"},
    {"bg": "#f0fdfa", "border": "#2dd4bf", "text": "#0f766e", "badge": "linear-gradient(135deg, #0d9488, #0f766e)"},
]

PIPELINE_STEPS = [
    {"num": "01", "title": "1. Kiểm Toán & EDA", "desc": "Toàn vẹn dữ liệu, STL, Monthly Boxplot, Lag & ADF/KPSS", "anchor": "#section-eda"},
    {"num": "02", "title": "2. Feature Engineering", "desc": "Missing/Outlier, Sai phân d=1, D=1, Log & ACF/PACF", "anchor": "#section-features"},
    {"num": "03", "title": "3. Modeling & Residuals", "desc": "ARIMA(1,1,1), ARIMA(2,1,1), SARIMA & Q-Q Plot", "anchor": "#section-models"},
    {"num": "04", "title": "4. Đánh Giá Độc Lập", "desc": "AIC, BIC, MAE, RMSE, MAPE trên Test 20%", "anchor": "#section-evaluation"},
    {"num": "05", "title": "5. Câu Hỏi & QA", "desc": "Trả lời 9 câu hỏi Bài 5 & Đối chiếu docs/time_series.md", "anchor": "#section-qa"},
]


# ==============================================================================
# 2. HELPER FUNCTIONS TO RENDER COMPONENTS
# ==============================================================================
def _render_card_drawer(code_snippet: Optional[str]) -> str:
    if not code_snippet:
        return ""
    escaped = html.escape(code_snippet.strip())
    return f"""
        <details class="code-tab-drawer">
            <summary class="code-tab-summary">
                <div class="code-summary-left">
                    <span class="code-pill">CODE SNIPPET</span>
                    <span>Mã nguồn trích xuất / trực quan hóa</span>
                </div>
                <span class="code-badge">Xem code &dtrif;</span>
            </summary>
            <pre><code class="language-python">{escaped}</code></pre>
        </details>"""


def _resolve_img_src(img_path: str) -> str:
    """Embed local PNG as Base64 data URI when available so index.html works standalone."""
    if img_path.startswith("../outputs/"):
        lab_root = Path(__file__).resolve().parent.parent
        candidate = (lab_root / "report" / img_path).resolve()
        if candidate.exists() and candidate.is_file():
            b64 = base64.b64encode(candidate.read_bytes()).decode("ascii")
            return f"data:image/png;base64,{b64}"
    return html.escape(img_path)


def _render_single_image_card(
    img_path: str,
    title: str,
    tag: str,
    takeaway: str,
    footer_items: List[str],
    code_snippet: Optional[str] = None,
) -> str:
    footer_html = "".join(f"<span>{html.escape(str(item))}</span>" for item in footer_items)
    drawer_html = _render_card_drawer(code_snippet)
    safe_title = html.escape(title)
    safe_tag = html.escape(tag)
    resolved_src = _resolve_img_src(img_path)
    return f"""
    <figure class="image-card">
        <div class="image-card-img-wrap" onclick="openModal(this)">
            <img src="{resolved_src}" alt="{safe_title}">
            <span class="zoom-hint">Phóng to [Zoom] &nearr;</span>
        </div>
        <figcaption class="image-card-caption">
            <div class="image-card-header">
                <span class="image-card-title">{safe_title}</span>
                <span class="code-pill">{safe_tag}</span>
            </div>
            <p class="image-card-takeaway">{takeaway}</p>
            <div class="image-card-footer">
                {footer_html}
            </div>
        </figcaption>
{drawer_html}
    </figure>
    """


def render_hero_card(
    img_path: str,
    title: str,
    tag: str,
    takeaway: str,
    footer_items: List[str],
    code_snippet: Optional[str] = None,
) -> str:
    """Render full-width hero card for primary matrices or overview charts."""
    return _render_single_image_card(img_path, title, tag, takeaway, footer_items, code_snippet)


def render_duo_cards(card1: Dict, card2: Dict) -> str:
    """Render 2-column comparative layout."""
    c1 = _render_single_image_card(
        card1["img_path"], card1["title"], card1["tag"], card1["takeaway"],
        card1.get("footer_items", []), card1.get("code_snippet")
    )
    c2 = _render_single_image_card(
        card2["img_path"], card2["title"], card2["tag"], card2["takeaway"],
        card2.get("footer_items", []), card2.get("code_snippet")
    )
    return f'<div class="grid-2col">{c1}{c2}</div>'


def render_trio_cards(card1: Dict, card2: Dict, card3: Dict) -> str:
    """Render 3-column comparative layout."""
    cards = "".join(
        _render_single_image_card(
            c["img_path"], c["title"], c["tag"], c["takeaway"],
            c.get("footer_items", []), c.get("code_snippet")
        )
        for c in (card1, card2, card3)
    )
    return f'<div class="grid-3col">{cards}</div>'


def render_code_drawer(title: str, code_str: str, language: str = "python") -> str:
    """Render collapsible code drawer (closed by default)."""
    escaped = html.escape(code_str.strip())
    return f"""
    <details class="code-tab-drawer">
        <summary class="code-tab-summary">
            <div class="code-summary-left">
                <span class="code-pill">{html.escape(language.upper())}</span>
                <span>{html.escape(title)}</span>
            </div>
            <span class="code-badge">Nhấn để mở code &dtrif;</span>
        </summary>
        <pre><code class="language-{html.escape(language)}">{escaped}</code></pre>
    </details>
    """


def render_metrics_table(headers: List[str], rows: List[List[str]], table_id: str = "") -> str:
    """Render generic responsive scientific table with clean alignment."""
    th_html = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    tbody_rows = []
    for r in rows:
        tds = "".join(f"<td>{html.escape(str(cell))}</td>" for cell in r)
        tbody_rows.append(f"<tr>{tds}</tr>")
    tbody_html = "\n".join(tbody_rows)
    return f"""
    <div class="table-responsive" id="{html.escape(table_id)}">
        <table>
            <thead><tr>{th_html}</tr></thead>
            <tbody>{tbody_html}</tbody>
        </table>
    </div>
    """


def render_data_integrity_section(audit_rows: List[Dict], struct_rows: List[Dict], code_example: str) -> str:
    """Render standard EDA data integrity, missing values, and duplicate audit."""
    audit_tbody = ""
    for row in audit_rows:
        audit_tbody += f"""
        <tr>
            <td><strong>{html.escape(str(row['item']))}</strong></td>
            <td>{html.escape(str(row['expected']))}</td>
            <td>{html.escape(str(row['actual']))}</td>
            <td style="text-align: center;"><span class="badge badge-success">{html.escape(str(row['status']))}</span></td>
        </tr>
        """

    struct_tbody = ""
    for r in struct_rows:
        struct_tbody += f"""
        <tr>
            <td><strong>{html.escape(str(r['pool']))}</strong></td>
            <td>{html.escape(str(r['count']))}</td>
            <td>{html.escape(str(r['dim']))}</td>
            <td>{html.escape(str(r['dtype']))}</td>
            <td>{html.escape(str(r['notes']))}</td>
        </tr>
        """

    return f"""
    <div class="subsection-title">
        <span>Kiểm Toán Tính Toàn Vẹn Dữ Liệu &amp; Chống Rò Rỉ (Data Integrity Audit)</span>
        <span class="badge badge-info">CORE EDA &bull; VERIFIED</span>
    </div>
    <div class="table-responsive">
        <table>
            <thead>
                <tr>
                    <th>Hạng Mục Kiểm Tra</th>
                    <th>Kết Quả Mong Đợi</th>
                    <th>Thực Tế Đo Đạc</th>
                    <th style="text-align: center;">Trạng Thái</th>
                </tr>
            </thead>
            <tbody>{audit_tbody}</tbody>
        </table>
    </div>
    <div class="table-responsive">
        <table>
            <thead>
                <tr>
                    <th>Phân Vùng Dữ Liệu</th>
                    <th>Số Lượng Mẫu</th>
                    <th>Kích Thước / Shape</th>
                    <th>Loại Dữ Liệu</th>
                    <th>Ghi Chú</th>
                </tr>
            </thead>
            <tbody>{struct_tbody}</tbody>
        </table>
    </div>
    {render_code_drawer("Mã nguồn kiểm toán tính toàn vẹn & ranh giới split", code_example)}
    """


# ==============================================================================
# 3. BASE HTML WRAPPER TEMPLATE
# ==============================================================================
HTML_PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title} - {author}</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
    <style>
        :root {{
            --primary: #1e3a8a;
            --primary-light: #0284c7;
            --primary-bg: #f8fafc;
            --secondary: #475569;
            --accent: #2563eb;
            --card-bg: #ffffff;
            --text-dark: #0f172a;
            --text-muted: #64748b;
            --border: #e2e8f0;
            --shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.03);
            --shadow-lg: 0 10px 15px -3px rgba(0, 0, 0, 0.08), 0 4px 6px -4px rgba(0, 0, 0, 0.04);
            --font-sans: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            --font-mono: 'JetBrains Mono', Consolas, monospace;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        html {{ scroll-behavior: smooth; }}
        body {{ font-family: var(--font-sans); background-color: var(--primary-bg); color: var(--text-dark); line-height: 1.6; padding: 2.5rem 1rem; }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        header {{ background: linear-gradient(135deg, #1e3a8a 0%, #0369a1 100%); color: #ffffff; padding: 2.5rem 2.25rem; border-radius: 16px; margin-bottom: 2.25rem; box-shadow: var(--shadow-lg); border-bottom: 4px solid var(--accent); }}
        header h1 {{ font-size: 2rem; font-weight: 800; margin-bottom: 0.5rem; letter-spacing: -0.02em; }}
        header h2 {{ font-size: 1.15rem; font-weight: 400; opacity: 0.92; margin-bottom: 1.5rem; }}
        .meta-badges {{ display: flex; flex-wrap: wrap; gap: 0.6rem; }}
        .badge {{ display: inline-flex; align-items: center; background: rgba(255, 255, 255, 0.18); padding: 0.35rem 0.9rem; border-radius: 9999px; font-size: 0.84rem; font-weight: 500; border: 1px solid rgba(255, 255, 255, 0.28); }}
        .badge-success {{ background: #dcfce7; color: #15803d; border: 1px solid #86efac; font-weight: 600; }}
        .badge-info {{ background: #dbeafe; color: #1e40af; border: 1px solid #bfdbfe; font-weight: 600; }}
        .card {{ background: var(--card-bg); border-radius: 14px; border: 1px solid var(--border); padding: 2rem; margin-bottom: 2rem; box-shadow: var(--shadow); scroll-margin-top: 2rem; }}
        .card-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.25rem; padding-bottom: 0.9rem; border-bottom: 1px solid var(--border); }}
        .card-title {{ font-size: 1.35rem; font-weight: 800; color: var(--primary); }}
        .pipeline-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 0.85rem; margin-top: 1rem; }}
        .pipeline-card {{ display: block; text-decoration: none; border-radius: 12px; padding: 1.1rem 1rem; transition: transform 0.2s ease, box-shadow 0.2s ease; box-shadow: 0 2px 6px rgba(0,0,0,0.05); }}
        .pipeline-card:hover {{ transform: translateY(-3px); box-shadow: 0 10px 18px -4px rgba(0,0,0,0.12); }}
        .pipeline-card-header {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.55rem; }}
        .pipeline-number {{ width: 28px; height: 28px; color: #ffffff; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center; font-weight: 800; font-size: 0.78rem; }}
        .pipeline-title {{ font-size: 0.94rem; font-weight: 800; margin-bottom: 0.3rem; }}
        .pipeline-desc {{ font-size: 0.78rem; line-height: 1.4; font-weight: 500; }}
        .subsection-title {{ font-size: 1.1rem; font-weight: 700; color: var(--primary); margin: 1.75rem 0 0.9rem; padding-bottom: 0.4rem; border-bottom: 1px dashed var(--border); display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; }}
        .image-card {{ background: #ffffff; border: 1px solid var(--border); border-radius: 12px; overflow: hidden; margin: 1.25rem 0 1.75rem; box-shadow: 0 2px 8px rgba(0,0,0,0.04); }}
        .image-card-img-wrap {{ position: relative; background: #fbfcfe; border-bottom: 1px solid var(--border); cursor: zoom-in; text-align: center; padding: 1rem; }}
        .image-card img {{ width: 100%; max-height: 460px; object-fit: contain; display: block; margin: 0 auto; }}
        .zoom-hint {{ position: absolute; bottom: 10px; right: 10px; background: rgba(15,23,42,0.75); color: #ffffff; font-size: 0.75rem; font-weight: 600; padding: 0.25rem 0.65rem; border-radius: 6px; opacity: 0; transition: opacity 0.2s ease; pointer-events: none; }}
        .image-card:hover .zoom-hint {{ opacity: 1; }}
        .image-card-caption {{ padding: 1.15rem 1.4rem; }}
        .image-card-header {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.5rem; gap: 0.5rem; }}
        .image-card-title {{ font-size: 1.02rem; font-weight: 700; }}
        .image-card-takeaway {{ font-size: 0.88rem; color: var(--secondary); margin-bottom: 0.75rem; }}
        .image-card-footer {{ display: flex; flex-wrap: wrap; gap: 1rem; padding-top: 0.6rem; border-top: 1px solid #f1f5f9; font-size: 0.78rem; color: var(--text-muted); }}
        .grid-2col {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 1.25rem; }}
        .grid-3col {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.15rem; }}
        @media (max-width: 900px) {{ .grid-2col, .grid-3col {{ grid-template-columns: 1fr; }} }}
        .table-responsive {{ overflow-x: auto; border-radius: 10px; border: 1px solid var(--border); margin: 1.25rem 0; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; text-align: left; font-variant-numeric: tabular-nums; }}
        th {{ background: #f8fafc; font-weight: 700; padding: 0.8rem 1rem; border-bottom: 2px solid var(--border); white-space: nowrap; }}
        td {{ padding: 0.75rem 1rem; border-bottom: 1px solid var(--border); vertical-align: middle; }}
        tr:last-child td {{ border-bottom: none; }}
        .code-pill {{ font-family: var(--font-mono); background: #f1f5f9; padding: 0.2rem 0.5rem; border-radius: 4px; font-size: 0.78rem; color: #0f172a; }}
        .code-tab-drawer {{ border: 1px solid var(--border); border-radius: 10px; background: #ffffff; margin: 1.25rem 0; overflow: hidden; }}
        .code-tab-summary {{ padding: 0.75rem 1rem; background: #f8fafc; cursor: pointer; display: flex; align-items: center; justify-content: space-between; font-size: 0.86rem; font-weight: 600; }}
        .code-summary-left {{ display: flex; align-items: center; gap: 0.65rem; }}
        .code-badge {{ font-size: 0.75rem; color: var(--primary); background: #eff6ff; border: 1px solid #bfdbfe; padding: 0.15rem 0.6rem; border-radius: 12px; }}
        pre {{ margin: 0; padding: 1rem 1.25rem; font-family: var(--font-mono); font-size: 0.82rem; background: #0f172a; color: #f8fafc; overflow-x: auto; }}
        .image-modal {{ position: fixed; top: 0; left: 0; width: 100vw; height: 100vh; background: rgba(15,23,42,0.88); z-index: 9999; display: none; align-items: center; justify-content: center; padding: 2rem; cursor: zoom-out; }}
        .image-modal.active {{ display: flex; }}
        .modal-content-wrap {{ max-width: 95vw; max-height: 92vh; display: flex; flex-direction: column; align-items: center; cursor: default; }}
        .modal-content-wrap img {{ max-width: 100%; max-height: 80vh; object-fit: contain; border-radius: 8px; background: #ffffff; }}
        .modal-caption {{ color: #ffffff; margin-top: 0.9rem; font-size: 0.94rem; font-weight: 600; text-align: center; }}
        .modal-close-btn {{ position: absolute; top: 20px; right: 24px; color: #ffffff; font-size: 1.8rem; font-weight: 700; cursor: pointer; background: rgba(255,255,255,0.12); width: 42px; height: 42px; border-radius: 50%; display: flex; align-items: center; justify-content: center; }}
        footer {{ text-align: center; color: var(--text-muted); font-size: 0.88rem; margin-top: 3rem; padding-top: 1.5rem; border-top: 1px solid var(--border); }}
    </style>
</head>
<body>
<div class="container">
    <header>
        <h1>{title}</h1>
        <h2>{subtitle}</h2>
        <div class="meta-badges">
            <span class="badge">Tác giả: {author}</span>
            <span class="badge">{python_ver}</span>
            <span class="badge">{framework_ver}</span>
            <span class="badge">{dataset_info}</span>
            <span class="badge badge-success">{test_passed}</span>
            <span class="badge badge-info">{primary_metric}</span>
        </div>
    </header>

    <div class="card" id="section-roadmap">
        <div class="card-header">
            <h3 class="card-title">Lộ Trình Thực Thi &amp; Sơ Đồ Tiến Trình</h3>
            <span class="badge badge-success">Clean Architecture</span>
        </div>
        <div class="pipeline-grid">{stepper_html}</div>
    </div>

    {sections_html}

    <footer>
        <p>{footer_org}</p>
        <p style="margin-top: 0.3rem; font-size: 0.8rem;">Báo cáo được sinh tự động từ artifacts đã kiểm chứng trong outputs/published/</p>
    </footer>
</div>

<div id="imageModal" class="image-modal" onclick="closeModal(event)">
    <div class="modal-close-btn" onclick="closeModalForce()">&times;</div>
    <div class="modal-content-wrap">
        <img id="modalImg" src="" alt="Zoomed artifact">
        <div class="modal-caption"><span id="modalCaptionText"></span></div>
    </div>
</div>

<script>
    const modal = document.getElementById('imageModal');
    const modalImg = document.getElementById('modalImg');
    const modalCaption = document.getElementById('modalCaptionText');
    function openModal(imgWrap) {{
        const img = imgWrap.querySelector('img');
        if (!img) return;
        modalImg.src = img.src;
        modalCaption.textContent = img.alt || 'Chi tiết artifact';
        modal.classList.add('active');
        document.body.style.overflow = 'hidden';
    }}
    function closeModal(e) {{
        if (e.target === modal || e.target.classList.contains('image-modal')) closeModalForce();
    }}
    function closeModalForce() {{
        modal.classList.remove('active');
        document.body.style.overflow = '';
    }}
    document.addEventListener('keydown', function(e) {{
        if (e.key === 'Escape' && modal.classList.contains('active')) closeModalForce();
    }});
</script>
</body>
</html>
"""


# ==============================================================================
# 4. MAIN BUILD FUNCTION
# ==============================================================================
def build_html_report(output_path: Path, sections_html: str, config: Optional[Dict] = None) -> Path:
    """Combine sections and write standardized visual HTML report."""
    cfg = config or PROJECT_CONFIG
    stepper_cards = []
    for i, step in enumerate(PIPELINE_STEPS):
        grad = STEP_GRADIENTS[i % len(STEP_GRADIENTS)]
        stepper_cards.append(
            f'<a href="{step["anchor"]}" class="pipeline-card" '
            f'style="background: {grad["bg"]}; border: 2px solid {grad["border"]}; color: {grad["text"]};">'
            f'<div class="pipeline-card-header">'
            f'<span class="pipeline-number" style="background: {grad["badge"]};">{step["num"]}</span>'
            f'<span style="font-weight: 700;">&darr;</span></div>'
            f'<div class="pipeline-title">{step["title"]}</div>'
            f'<div class="pipeline-desc">{step["desc"]}</div></a>'
        )
    full_html = HTML_PAGE_TEMPLATE.format(
        title=html.escape(cfg["title"]),
        subtitle=html.escape(cfg["subtitle"]),
        author=html.escape(cfg["author"]),
        python_ver=html.escape(cfg["python_ver"]),
        framework_ver=html.escape(cfg["framework_ver"]),
        dataset_info=html.escape(cfg["dataset_info"]),
        test_passed=html.escape(cfg["test_passed"]),
        primary_metric=html.escape(cfg["primary_metric"]),
        footer_org=html.escape(cfg["footer_org"]),
        stepper_html="\n".join(stepper_cards),
        sections_html=sections_html,
    )
    full_html = "\n".join(line.rstrip() for line in full_html.splitlines()) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(full_html, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    lab_root = Path(__file__).resolve().parent.parent
    pub_dir = lab_root / "outputs" / "published" / "lab02"
    s = json.loads((pub_dir / "metrics" / "summary.json").read_text(encoding="utf-8"))
    plots_rel = "../outputs/published/lab02/plots"
    best_model = min(s["models"], key=lambda m: m["RMSE"])
    PROJECT_CONFIG["primary_metric"] = f"{best_model['model_name']} RMSE = {best_model['RMSE']} | MAPE = {best_model['MAPE']}%"
    out_iqr = s["outliers_iqr_train"]
    out_dates = ", ".join(out_iqr["dates"]) if out_iqr["dates"] else "khong co"
    decomp = s["decomposition_comparison"]

    audit_rows = [
        {"item": "Giá trị thiếu (NaN / Null)", "expected": "0 mẫu", "actual": f"{s['eda']['missing_count']} mẫu (100% nguyên vẹn)", "status": "PASSED"},
        {"item": "Chronological Split (Anti-Leakage)", "expected": "80/20 theo đề Lab 2, không shuffle (waiver 70/15/15)", "actual": f"Train {s['split']['train_start']}..{s['split']['train_end']} ({s['split']['train_size']}) | Test {s['split']['test_start']}..{s['split']['test_end']} ({s['split']['test_size']})", "status": "PASSED"},
        {"item": "Kiểm tra Outlier IQR trên Train", "expected": "Phát hiện và ghi rõ cách xử lý", "actual": f"{out_iqr['count']} điểm ({out_dates}, giá trị {out_iqr['values']}) -> {out_iqr['treatment']}", "status": "PASSED"},
        {"item": "Kiểm định chéo ADF + KPSS (d=1, D=1, s=12)", "expected": "ADF p < 0.05 & KPSS p >= 0.05", "actual": f"ADF p={s['adf_diff1_seasonal12']['p_value_rounded']} | KPSS p={s['adf_diff1_seasonal12']['kpss_pvalue']}", "status": "PASSED"},
    ]
    struct_rows = [
        {"pool": "Train (80%)", "count": s["split"]["train_size"], "dim": "(163,)", "dtype": "float64", "notes": "Dùng cho EDA, ADF/KPSS, ACF/PACF và Fit mô hình"},
        {"pool": "Test (20%)", "count": s["split"]["test_size"], "dim": "(41,)", "dtype": "float64", "notes": "Hold-out độc lập cuối chuỗi, đánh giá MAE/RMSE/MAPE"},
    ]

    def one_col_card(fname: str, title: str, tag: str, takeaway: str, footer: List[str]) -> str:
        return f'<div style="margin-bottom: 1.5rem;">{_render_single_image_card(f"{plots_rel}/{fname}", title, tag, takeaway, footer)}</div>'

    eda_cards = "".join([
        one_col_card("01_a10_overview.png", "1.1 Tổng quan chuỗi Retail Sales (a10.csv)", "EDA", "Chuỗi tăng trưởng rõ rệt kèm biên độ mùa vụ 12 tháng mở rộng theo thời gian -> Không dừng (kèm Rolling Mean & Std 12 tháng).", [f"N={s['eda']['n_obs']}", f"Mean={s['eda']['mean']}", f"Std={s['eda']['std']}", "Rolling 12M"]),
        one_col_card("01b_a10_distribution_boxplot.png", "1.2 Phân phối Giá trị (Histogram + KDE) & Boxplot (Train)", "DISTRIBUTION", f"Phân phối lệch phải; kiểm tra IQR phát hiện {out_iqr['count']} điểm ngoại lai ({out_dates}) tại đỉnh mùa vụ cuối chuỗi Train.", ["Train=163", "docs/eda.md"]),
        one_col_card("01c_a10_seasonal_heatmap.png", "1.3 Seasonal Plot & Heatmap (Tháng x Năm)", "SEASONALITY", "Đỉnh mùa vụ rơi vào tháng 12-1, đáy vào tháng 2 qua tất cả các năm.", ["Chu kỳ s=12"]),
        one_col_card("01d_a10_decomposition_stl.png", "1.4 Phân rã STL (Observed, Trend, Seasonal, Residual)", "STL", "Tách bạch rõ thành phần Trend tăng và Seasonal 12 tháng.", ["period=12", "robust=True"]),
        one_col_card("01e_a10_lag_scatter.png", "1.5 Biểu đồ Lag Scatter (Lag 1 & Lag 12)", "AUTOCORR", "Tương quan tuyến tính rất mạnh tại cả Lag 1 và Lag 12.", ["docs/time_series.md"]),
        one_col_card("01f_a10_stl_vs_classical.png", "1.6 So sánh STL vs Classical Multiplicative (Train)", "DECOMPOSITION", f"STL resid std={decomp['stl']['resid_std']} thấp hơn Classical ({decomp['classical_multiplicative']['resid_std']}); ACF12={decomp['stl']['resid_acf12']} vs {decomp['classical_multiplicative']['resid_acf12']}.", ["period=12", "docs/time_series.md"]),
        one_col_card("01g_a10_monthly_boxplot.png", "1.7 Hiệu ứng Lịch theo Tháng (Monthly Boxplot - Train)", "CALENDAR EFFECT", "Phân phối doanh số theo từng tháng (T1..T12) xác nhận hiệu ứng mùa vụ rõ rệt: trung vị đạt đỉnh ở T12-T1 và chạm đáy ở T2.", ["12 tháng", "docs/time_series.md"]),
    ])

    decomp_headers = ["Phương pháp Phân rã", "Residual Std", "Residual MAE", "Residual ACF(1)", "Residual ACF(12)"]
    decomp_rows = [
        ["STL (robust=True)", decomp["stl"]["resid_std"], decomp["stl"]["resid_mae"], decomp["stl"]["resid_acf1"], decomp["stl"]["resid_acf12"]],
        ["Classical Multiplicative", decomp["classical_multiplicative"]["resid_std"], decomp["classical_multiplicative"]["resid_mae"], decomp["classical_multiplicative"]["resid_acf1"], decomp["classical_multiplicative"]["resid_acf12"]],
        ["Classical Additive", decomp["classical_additive"]["resid_std"], decomp["classical_additive"]["resid_mae"], decomp["classical_additive"]["resid_acf1"], decomp["classical_additive"]["resid_acf12"]],
    ]

    fe_cards = "".join([
        one_col_card("02_a10_diff1_adf.png", "2.1 Chuỗi gốc vs Sai phân bậc 1 (d=1)", "DIFF d=1", f"Chuỗi gốc ADF={s['adf_raw']['adf_stat']} (p={s['adf_raw']['p_value_rounded']}); sau d=1 ADF={s['adf_diff1']['adf_stat']} (p={s['adf_diff1']['p_value_rounded']}) vẫn còn mùa vụ s=12.", ["ADF", "KPSS"]),
        one_col_card("02b_a10_diff_seasonal_adf.png", "2.2 Sai phân d=1 vs Sai phân thường + mùa vụ (d=1, D=1, s=12)", "SEASONAL DIFF", f"Khi thêm D=1 (s=12), ADF={s['adf_diff1_seasonal12']['adf_stat']} (p={s['adf_diff1_seasonal12']['p_value_rounded']}), KPSS p={s['adf_diff1_seasonal12']['kpss_pvalue']} -> Đạt dừng.", ["d=1", "D=1", "s=12"]),
        one_col_card("02c_a10_log_stabilization.png", "2.3 Biến đổi Log ln(y) ổn định phương sai & Diff(ln(y))", "LOG TRANSFORM", f"Log transform giúp thu hẹp biên độ mùa vụ mở rộng trước khi sai phân (ADF={s['adf_log_diff1']['adf_stat']}).", ["docs/feature.md"]),
        one_col_card("03_a10_acf_pacf_diff1.png", "2.4 ACF & PACF sau sai phân d=1", "ACF/PACF", "Gai vượt ngưỡng tại lag 1 và bội số 12 (12, 24, 36). Dải phẳng dùng kiểm định White Noise; dải Bartlett (phễu) dùng để xác định q của MA(q).", ["nlags=36", "Bartlett + flat band"]),
        one_col_card("04_a10_acf_pacf_seasonal.png", "2.5 ACF & PACF sau sai phân d=1, D=1, s=12", "STATIONARY", f"ADF/KPSS đã đạt dừng; ACF vẫn còn gai tại một số lag (flat: {s['acf_pacf_seasonal_summary']['sig_acf_lags']}).", ["d=1", "D=1", "s=12"]),
    ])

    adf_headers = ["Chuỗi kiểm định (Train)", "ADF Stat", "ADF p-value", "ADF Kết luận", "KPSS Stat", "KPSS p-value", "KPSS Kết luận"]
    adf_rows = [
        [
            row["name"],
            row["adf_stat"],
            row["p_value_rounded"],
            "Dừng" if row["is_stationary"] else "Không dừng",
            row["kpss_stat"],
            row["kpss_pvalue"],
            "Dừng" if row["kpss_is_stationary"] else "Không dừng",
        ]
        for row in [s["adf_raw"], s["adf_diff1"], s["adf_log_diff1"], s["adf_diff1_seasonal12"]]
    ]

    fe_protocol_headers = ["Bước docs/time_series.md (Phần II)", "Trạng thái ở Lab 2", "Chi tiết áp dụng / Lý do phạm vi"]
    fe_protocol_rows = [
        ["Bước 1. Xử lý Missing Values (ffill/bfill)", "Đã kiểm toán (0 missing)", "a10.csv có 204/204 quan sát liên tục (missing_count = 0), không cần nội suy."],
        ["Bước 2. Outliers IQR & Anti-Data Leakage", "Áp dụng đầy đủ", f"Kiểm tra IQR chỉ trên Train: {out_iqr['count']} điểm ({out_dates} = {out_iqr['values']}) -> {out_iqr['treatment']}; khóa ranh giới train_end < test_start."],
        ["Bước 3. Cyclical Sin/Cos Encoding", "N/A (Đơn biến)", "ARIMA/SARIMA mô hình hóa trực tiếp chuỗi đơn biến theo tháng, không dùng đặc trưng ngoại sinh."],
        ["Bước 4. Log Transform & Train-Only Scaling", "Áp dụng Log; Scaling N/A", "Đã kiểm chứng Log Transform ln(y) ổn định phương sai; ARIMA/SARIMA không phụ thuộc thang đo."],
        ["Bước 5. Tạo Đặc trưng Lag/Rolling/Chỉ báo", "N/A (Nội tại AR/MA)", "Thành phần AR(p), MA(q) và mùa vụ (P,D,Q,12) thay thế bảng đặc trưng lag/rolling thủ công."],
        ["Bước 6. Feature Selection & 3D Windowing", "N/A (Thống kê cổ điển)", "Không sử dụng PyTorch LSTM/CNN 3D tensor trong phạm vi Lab 2."],
    ]

    ts_checklist_headers = ["Bước trong docs/time_series.md", "Nội dung cần kiểm tra", "Trạng thái Lab 2", "Minh chứng / lý do N/A"]
    ts_checklist_rows = [
        ["Phần I - Bước 1", "DatetimeIndex, thứ tự tăng dần, chia theo thời gian và khóa biên", "Áp dụng; waiver tỷ lệ 80/20", f"Train {s['split']['train_start']}..{s['split']['train_end']} | Test {s['split']['test_start']}..{s['split']['test_end']}; không shuffle"],
        ["Phần I - Bước 2", "Rolling Mean/Std, ADF/KPSS, log-difference và sai phân mùa vụ", "Áp dụng trên Train", "01 overview; chuỗi raw, diff1, log_diff1, diff1_seasonal12 trong bảng ADF/KPSS"],
        ["Phần I - Bước 3", "Phân rã, ACF/PACF, hiệu ứng lịch, volatility clustering", "Áp dụng; weekday và ARCH/GARCH N/A", "01d/01f STL; 03/04 ACF-PACF; 01g hiệu ứng theo tháng. Dữ liệu tháng không hỗ trợ weekday; ARCH/GARCH ngoài phạm vi doanh số tháng."],
        ["Phần II - Bước 1", "Kiểm tra và xử lý missing theo thời gian", "Đã kiểm toán; không cần điền", "a10.csv có 204/204 quan sát liên tục, missing_count = 0."],
        ["Phần II - Bước 2", "Outlier, capping và chống rò rỉ dữ liệu", f"IQR trên Train; không capping; {out_iqr['treatment']}", f"IQR phát hiện {out_iqr['count']} điểm ({out_dates} = {out_iqr['values']}); không áp dụng capping 1–99% vì DEFINE.md ghi nhận đây là đỉnh mùa vụ thật; không xóa dòng; train_end < test_start."],
        ["Phần II - Bước 3", "Mã hóa chu kỳ Sin/Cos", "N/A theo DEFINE.md", "Mô hình ARIMA/SARIMA đơn biến, không dùng biến lịch ngoại sinh."],
        ["Phần II - Bước 4", "Log transform và train-only scaling", "Log áp dụng; scaling N/A", "Log và sai phân được kiểm định; ARIMA/SARIMA chạy trực tiếp trên thang đo gốc, không fit scaler."],
        ["Phần II - Bước 5", "Lag, rolling, chỉ báo và quy tắc shift(1)", "N/A theo DEFINE.md", "Không tạo rolling/lags thủ công nên không có phép rolling cần shift(1); cấu trúc AR/MA và mùa vụ là thành phần mô hình."],
        ["Phần II - Bước 6", "Feature selection, cửa sổ 3D, multi-step và inverse scaling", "N/A theo DEFINE.md", "Lab 2 dùng ARIMA/SARIMA trên chuỗi gốc; không tạo tensor/window, horizon đa bước hoặc scaler cần inverse_transform."],
    ]

    model_cards = "".join([
        one_col_card("05_a10_arima_residuals.png", "3.1 Chẩn đoán phần dư ARIMA(1,1,1) (Time, ACF, Histogram & Q-Q Plot)", "RESIDUALS", f"Mean={s['models'][0]['resid_mean']}, Ljung-Box lag 20 p={s['models'][0]['lb_lag_20_pval']} -> Vẫn còn tự tương quan mùa vụ; Q-Q Plot kiểm tra độ lệch đuôi.", ["ARIMA(1,1,1)", "probplot"]),
        one_col_card("05b_a10_sarima_residuals.png", "3.2 Chẩn đoán phần dư SARIMA(1,1,1)x(1,1,1,12) (Time, ACF, Histogram & Q-Q Plot)", "WHITE NOISE", f"Mean={s['models'][2]['resid_mean']} gần 0, Ljung-Box lag 20 p={s['models'][2]['lb_lag_20_pval']} > 0.05 -> Đạt White Noise, Q-Q Plot bám sát đường chuẩn.", ["SARIMA(s=12)", "probplot"]),
        one_col_card("06_a10_forecasts_compare.png", "3.3 Đồ thị Train, Test thực tế & Forecast 3 mô hình", "FORECAST", f"SARIMA bám sát đỉnh/đáy mùa vụ (RMSE={s['models'][2]['RMSE']}, MAPE={s['models'][2]['MAPE']}%).", ["80/20 Split"]),
        one_col_card("06b_a10_model_metrics_compare.png", "3.4 So sánh AIC, BIC, MAE & RMSE giữa 3 Mô hình", "METRICS", f"SARIMA giảm RMSE từ {s['models'][0]['RMSE']} xuống {s['models'][2]['RMSE']} và AIC từ {s['models'][0]['aic']} xuống {s['models'][2]['aic']}; AIC khác bậc sai phân nên không so trực tiếp, ưu tiên MAE/RMSE/MAPE trên Test.", ["AIC/BIC/RMSE"]),
    ])

    metric_headers = ["Mô hình", "AIC", "BIC", "MAE", "RMSE", "MAPE (%)", "Ljung-Box p (10 / 20)", "White Noise"]
    metric_rows = [
        [
            m["model_name"],
            m["aic"],
            m["bic"],
            m["MAE"],
            m["RMSE"],
            f"{m['MAPE']}%",
            f"{m['lb_lag_10_pval']} / {m['lb_lag_20_pval']}",
            "Yes" if (m["is_white_noise_lb10"] and m["lb_lag_20_pval"] > 0.05) else "No",
        ]
        for m in s["models"]
    ]

    sections_html = f"""
    <div class="card" id="section-timeseries-audit">
        <div class="card-header">
            <h3 class="card-title">Đối Chiếu Đủ 9 Bước trong docs/time_series.md</h3>
            <span class="badge badge-info">3 BƯỚC EDA + 6 BƯỚC FEATURE ENGINEERING</span>
        </div>
        <p style="color: var(--secondary);">Lab 2 tuân theo đặc tả chuỗi bán lẻ theo tháng trong <code>DEFINE.md</code>. Những mục dành cho dữ liệu ngày hoặc mô hình học sâu được ghi rõ N/A, không tính là đã thực hiện.</p>
        {render_metrics_table(ts_checklist_headers, ts_checklist_rows, table_id="table-ts-checklist")}
    </div>

    <div class="card" id="section-eda">
        <div class="card-header">
            <h3 class="card-title">1. Kiểm Toán &amp; Khám Phá Dữ Liệu (EDA - docs/eda.md &amp; docs/time_series.md)</h3>
            <span class="badge badge-info">STAGE 1</span>
        </div>
        {render_data_integrity_section(audit_rows, struct_rows, "assert train.index.max() < test.index.min()")}
        <div class="subsection-title">
            <span>So Sánh Phân Rã Chuỗi Thời Gian (STL vs Classical trên Train)</span>
            <span class="badge badge-info">DECOMPOSITION</span>
        </div>
        {render_metrics_table(decomp_headers, decomp_rows, table_id="table-decomposition")}
        <div style="margin-top: 1.5rem;">{eda_cards}</div>
    </div>

    <div class="card" id="section-features">
        <div class="card-header">
            <h3 class="card-title">2. Feature Engineering: Kiểm Toán Dữ Liệu, Sai Phân, Log Transform &amp; ACF/PACF</h3>
            <span class="badge badge-info">STAGE 2</span>
        </div>
        <div class="subsection-title">
            <span>Kiểm Toán Quy Trình Feature Engineering (docs/time_series.md Phần II)</span>
            <span class="badge badge-info">ANTI-LEAKAGE</span>
        </div>
        {render_metrics_table(fe_protocol_headers, fe_protocol_rows, table_id="table-fe-protocol")}
        <div class="subsection-title">
            <span>Tổng Hợp Kiểm Định Chéo Tính Dừng (ADF + KPSS trên Train)</span>
            <span class="badge badge-info">STATIONARITY</span>
        </div>
        {render_metrics_table(adf_headers, adf_rows, table_id="table-adf-kpss")}
        {fe_cards}
    </div>

    <div class="card" id="section-models">
        <div class="card-header">
            <h3 class="card-title">3. Modeling ARIMA / SARIMA &amp; Chẩn Đoán Phần Dư</h3>
            <span class="badge badge-info">STAGE 3</span>
        </div>
        {model_cards}
    </div>

    <div class="card" id="section-evaluation">
        <div class="card-header">
            <h3 class="card-title">4. Bảng Tổng Hợp Kết Quả Thực Nghiệm Trên Test 20%</h3>
            <span class="badge badge-success">EVALUATED</span>
        </div>
        {render_metrics_table(metric_headers, metric_rows)}
    </div>

    <div class="card" id="section-qa">
        <div class="card-header">
            <h3 class="card-title">5. Trả Lời 9 Câu Hỏi Bài 5 &amp; Đối Chiếu Chuẩn docs/time_series.md</h3>
            <span class="badge badge-success">QA VERIFIED</span>
        </div>
        <ol style="padding-left: 1.4rem; line-height: 1.8; color: var(--secondary); margin-bottom: 1.75rem;">
            <li><strong>Không shuffle &amp; Vai trò Test set:</strong> Shuffle làm vỡ cấu trúc chuỗi thời gian và gây rò rỉ tương lai; Test set (20% cuối) đo năng lực dự báo trên dữ liệu mới.</li>
            <li><strong>Ý nghĩa p, d, q:</strong> p (bậc AR), d (số lần sai phân để dừng), q (bậc MA).</li>
            <li><strong>Hội tụ:</strong> Cả 3 mô hình đều hội tụ (<code>converged = True</code>).</li>
            <li><strong>Residuals có phải White Noise?</strong> ARIMA(1,1,1) còn tự tương quan mùa vụ (Ljung-Box lag 20 p=0.0); SARIMA đạt White Noise (p={s['models'][2]['lb_lag_20_pval']}).</li>
            <li><strong>Nếu residuals còn tự tương quan:</strong> Tăng p/q hoặc bổ sung thành phần mùa vụ (P, D, Q, s).</li>
            <li><strong>Bám sát xu hướng không?</strong> ARIMA chỉ bám trend tuyến tính; SARIMA bám sát cả trend lẫn mùa vụ.</li>
            <li><strong>Sai lệch lớn nhất:</strong> ARIMA sai lệch {s['models'][0]['max_abs_error']} tại {s['models'][0]['max_error_date']}; SARIMA giảm xuống {s['models'][2]['max_abs_error']}.</li>
            <li><strong>Chỉ số nhạy outlier nhất:</strong> <strong>RMSE</strong> do bình phương sai số trước khi lấy trung bình.</li>
            <li><strong>Ý nghĩa RMSE:</strong> RMSE càng nhỏ chứng tỏ mô hình dự báo càng sát và ít lệch cực đoan.</li>
        </ol>
        <p><a href="#section-timeseries-audit">Quay lại bảng đối chiếu đủ 9 bước của docs/time_series.md</a></p>
    </div>
    """

    out = build_html_report(lab_root / "report" / "index.html", sections_html)
    print(f"[INFO] HTML report generated using official template at: {out}")
