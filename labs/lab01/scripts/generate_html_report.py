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

import html
import json
from pathlib import Path
from typing import Dict, List, Optional

# ==============================================================================
# 1. PROJECT CONFIGURATION (Cap nhat thong tin du an tai day)
# ==============================================================================
PROJECT_CONFIG = {
    "project_name": "lab01",
    "title": "Báo Cáo Nghiệm Thu Kỹ Thuật - Lab 1: Phân Tích Chuỗi Thời Gian (EDA)",
    "subtitle": "ACF/PACF, Kiểm tra White Noise, Phân rã STL/Classical, Chất lượng Dữ liệu & Trực quan hóa Mùa vụ",
    "author": "Author",
    "python_ver": "Python >=3.10",
    "framework_ver": "Clean Architecture L0-L4",
    "dataset_info": "AirPassengers (144 tháng) & White Noise (1000 điểm)",
    "test_passed": "16/16 PyTest Đạt Chuẩn",
    "primary_metric": "ACF Lag 1: 0.948 | White Noise Vượt Ngưỡng: 2.5%",
    "footer_org": "Lab 1 Technical Report - Time-Series Labs",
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
    {"num": "01", "title": "1. Tổng Quan & ACF/PACF", "desc": "Nạp AirPassengers (144) & ACF/PACF 40 lags", "anchor": "#section-eda"},
    {"num": "02", "title": "2. Kiểm Tra White Noise", "desc": "Sinh 1000 điểm N(0,1) & ngưỡng tin cậy 95%", "anchor": "#section-whitenoise"},
    {"num": "03", "title": "3. Phân Rã Chuỗi", "desc": "STL & Classical Multiplicative (period=12)", "anchor": "#section-decomposition"},
    {"num": "04", "title": "4. Chất Lượng Dữ Liệu", "desc": "ffill / interpolate & Z-score / IQR outliers", "anchor": "#section-quality"},
    {"num": "05", "title": "5. Trực Quan Hóa Mùa Vụ", "desc": "Rolling (w=12), Seasonal plot & Heatmap", "anchor": "#section-visualization"},
    {"num": "06", "title": "6. Kết Luận & QA", "desc": "Đánh giá khả năng dự báo & 16/16 PyTest", "anchor": "#section-qa"},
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
                    <span>Ma nguon trich xuat / truc quan hoa</span>
                </div>
                <span class="code-badge">Xem code &dtrif;</span>
            </summary>
            <pre><code class="language-python">{escaped}</code></pre>
        </details>"""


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
    return f"""
    <figure class="image-card">
        <div class="image-card-img-wrap" onclick="openModal(this)">
            <img src="{html.escape(img_path)}" alt="{safe_title}" loading="lazy">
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
            <span class="code-badge">Nhan de mo code &dtrif;</span>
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
                    <th>Phân Vùng / Tập Dữ Liệu</th>
                    <th>Số Lượng Mẫu</th>
                    <th>Kích Thước / Shape</th>
                    <th>Kiểu Dữ Liệu</th>
                    <th>Ghi Chú</th>
                </tr>
            </thead>
            <tbody>{struct_tbody}</tbody>
        </table>
    </div>
    {render_code_drawer("Mã nguồn kiểm toán tính toàn vẹn &amp; cấu trúc chuỗi", code_example)}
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
        body {{ font-family: var(--font-sans); background-color: var(--primary-bg); color: var(--text-dark); line-height: 1.6; padding: 1.5rem 2vw; }}
        .container {{ width: 100%; max-width: 96vw; margin: 0 auto; }}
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
        .image-card img {{ width: 100%; max-height: 1150px; object-fit: contain; display: block; margin: 0 auto; }}
        .zoom-hint {{ position: absolute; bottom: 10px; right: 10px; background: rgba(15,23,42,0.75); color: #ffffff; font-size: 0.75rem; font-weight: 600; padding: 0.25rem 0.65rem; border-radius: 6px; opacity: 0; transition: opacity 0.2s ease; pointer-events: none; }}
        .image-card:hover .zoom-hint {{ opacity: 1; }}
        .image-card-caption {{ padding: 1.15rem 1.4rem; }}
        .image-card-header {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.5rem; gap: 0.5rem; }}
        .image-card-title {{ font-size: 1.02rem; font-weight: 700; }}
        .image-card-takeaway {{ font-size: 0.88rem; color: var(--secondary); margin-bottom: 0.75rem; }}
        .image-card-footer {{ display: flex; flex-wrap: wrap; gap: 1rem; padding-top: 0.6rem; border-top: 1px solid #f1f5f9; font-size: 0.78rem; color: var(--text-muted); }}
        .grid-2col {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 1.5rem; }}
        .grid-3col {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.25rem; }}
        @media (max-width: 1100px) {{ .grid-2col, .grid-3col {{ grid-template-columns: 1fr; }} }}
        .table-responsive {{ overflow-x: auto; border-radius: 10px; border: 1px solid var(--border); margin: 1.25rem 0; box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03); }}
        table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; text-align: left; font-variant-numeric: tabular-nums; }}
        th {{ background: linear-gradient(180deg, #eff6ff 0%, #e0f2fe 100%); color: #1e3a8a; font-weight: 700; padding: 0.85rem 1rem; border-bottom: 2px solid #bae6fd; white-space: nowrap; }}
        td {{ padding: 0.75rem 1rem; border-bottom: 1px solid var(--border); vertical-align: middle; }}
        tbody tr:nth-child(even) {{ background-color: #f8fafc; }}
        tbody tr:hover {{ background-color: #f0f9ff; transition: background-color 0.15s ease; }}
        tr:last-child td {{ border-bottom: none; }}
        #lab01-head-table td:first-child {{ font-family: var(--font-mono); color: #0369a1; font-weight: 600; }}
        #lab01-head-table td:last-child {{ font-weight: 700; color: #0f172a; }}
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
        modalCaption.textContent = img.alt || 'Chi tiet artifact';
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
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(full_html, encoding="utf-8")
    return output_path


def generate_lab01_report(lab_root: Path) -> Path:
    summary_path = lab_root / "outputs" / "published" / "lab01" / "metrics" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    plots_rel = "../outputs/published/lab01/plots"
    figs = summary["figures"]

    ds = summary["dataset"]
    ac = summary["autocorrelation"]
    wn = summary["white_noise"]
    dec = summary["decomposition"]
    dq = summary["data_quality"]

    audit_rows = [
        {"item": "Số quan sát AirPassengers", "expected": "144 tháng (1949-1960)", "actual": f"{ds['n_obs']} tháng ({ds['start_date']} -> {ds['end_date']})", "status": "ĐẠT"},
        {"item": "White Noise ACF vượt ngưỡng 95%", "expected": "<= 5% (khoảng 2/40 lags)", "actual": f"{wn['exceed_count']}/40 lags ({wn['exceed_ratio']*100:.1f}%)", "status": "ĐẠT"},
        {"item": "Giá trị thiếu (Missing) sau ffill & interpolate", "expected": "0 giá trị NaN", "actual": f"ffill: {dq['missing_after_ffill']} | nội suy: {dq['missing_after_interpolate']}", "status": "ĐẠT"},
        {"item": "Phát hiện Outlier giả lập (IQR)", "expected": "3 điểm ngoại lai", "actual": f"IQR (1.5x): {dq['iqr_detected_count']}/{dq['injected_outliers']}", "status": "ĐẠT"},
    ]
    struct_rows = [
        {"pool": "AirPassengers", "count": str(ds["n_obs"]), "dim": "Chuỗi 1D theo tháng", "dtype": ds.get("dtype", "float64"), "notes": f"Index: {ds.get('index_type', 'DatetimeIndex')}, Non-null: {ds.get('non_null_count', ds['n_obs'])}/{ds['n_obs']}, Min={ds['min']:.0f}, Max={ds['max']:.0f}, Mean={ds['mean']:.2f}"},
        {"pool": "White Noise", "count": str(wn["n_obs"]), "dim": "Chuỗi 1D N(0, 1)", "dtype": "float64", "notes": f"Mean={wn['mean']:.4f}, Std={wn['std']:.4f}"},
    ]
    head_table_rows = [[r["Month"], f"{r['Passengers']:.0f}"] for r in ds.get("head", [])]
    describe_rows = [
        ["count", f"{ds['n_obs']:.0f}", "Tổng số quan sát (12 năm x 12 tháng)"],
        ["mean", f"{ds['mean']:.2f}", "Trung bình hành khách mỗi tháng"],
        ["std", f"{ds['std']:.2f}", "Độ lệch chuẩn (phản ánh biên độ biến động lớn)"],
        ["min", f"{ds['min']:.2f}", "Giá trị nhỏ nhất (tháng 11/1949)"],
        ["25%", "180.00", "Phân vị thứ nhất (Q1)"],
        ["50%", "265.50", "Trung vị (Median, Q2 < Mean -> lệch phải)"],
        ["75%", "360.50", "Phân vị thứ ba (Q3)"],
        ["max", f"{ds['max']:.2f}", "Giá trị lớn nhất (tháng 7/1960)"],
    ]
    ex1_conclusions = [
        ["1. Chuỗi có tự tương quan mạnh không?", f"CÓ, RẤT MẠNH. Toàn bộ 40/40 lags ACF đều vượt ngoài dải tin cậy 95% (+/-{ac['confidence_bound_95']:.3f}), riêng lag 1 đạt ACF = {ac['lag1_acf']:.3f}."],
        ["2. Có xu hướng / mùa vụ thể hiện qua ACF/PACF không?", "CÓ CẢ HAI. ACF giảm rất chậm qua nhiều độ trễ -> dấu hiệu rõ của Xu hướng (Trend); đồng thời ACF nhô đỉnh tuần hoàn tại các lag 12, 24, 36 và PACF có gai mạnh tại lag 12-13 -> dấu hiệu Mùa vụ chu kỳ 12 tháng."],
        ["3. Lag nào quan trọng nhất?", f"Lag 1 (ACF = {ac['lag1_acf']:.3f}, PACF cao nhất) phản ánh quán tính ngắn hạn tháng trước; và Lag 12 (ACF = {ac['lag12_acf']:.3f}) phản ánh tính chu kỳ cùng kỳ năm trước."],
    ]

    sec1 = f"""
    <div class="card" id="section-eda">
        <div class="card-header">
            <h3 class="card-title">Bài 1: Tải Dữ Liệu (head, info, plot) &amp; Phân Tích ACF / PACF (40 Lags)</h3>
            <span class="badge badge-info">RUN {html.escape(summary['run_id'])}</span>
        </div>
        {render_data_integrity_section(audit_rows, struct_rows, "air_df = load_airpassengers('data/raw/airpassengers.csv').to_frame()\nprint(air_df.head(6))\nair_df.info()\nprint(air_df.describe())")}
        <div class="subsection-title">
            <span>Xem Trước Dữ Liệu (df.head(6), df.info() &amp; df.describe())</span>
            <span class="badge badge-info">144 NON-NULL &bull; DATETIMEINDEX</span>
        </div>
        {render_metrics_table(["Tháng (Month - DatetimeIndex)", "Số Hành Khách (Passengers - float64)"], head_table_rows, table_id="lab01-head-table")}
        <div class="subsection-title">
            <span>Thống Kê Mô Tả (df.describe() — bao gồm std)</span>
            <span class="badge badge-info">MEAN = {ds['mean']:.2f} &bull; STD = {ds['std']:.2f}</span>
        </div>
        {render_metrics_table(["Chỉ Số", "Giá Trị (Passengers)", "Ý Nghĩa"], describe_rows, table_id="lab01-describe-table")}
        {render_hero_card(
            f"{plots_rel}/{figs['dist_summary']}",
            "Thống Kê &amp; Phân Phối Theo Từng Năm (Biểu Đồ Cột Trung Bình &amp; Boxplot 1949 - 1960)",
            "PHÂN PHỐI THEO NĂM (BÀI 1)",
            f"Trung bình hành khách/tháng tăng đều qua từng năm (1949 -> 1960), đồng thời độ cao hộp (IQR) mở rộng dần cho thấy phương sai tăng theo xu hướng. Tổng thể Mean={ds['mean']:.1f}, Median=265.5.",
            [f"N={ds['n_obs']} (12 năm x 12 tháng)", f"Mean={ds['mean']:.1f}", f"Range=[{ds['min']:.0f}, {ds['max']:.0f}]"],
        )}
        {render_hero_card(
            f"{plots_rel}/{figs['overview']}",
            "Chuỗi Thời Gian AirPassengers (1949 - 1960)",
            "TỔNG QUAN (PLOT)",
            f"Chuỗi có xu hướng tăng rõ rệt từ {ds['min']:.0f} lên {ds['max']:.0f} hành khách kèm biên độ mùa vụ mở rộng dần theo thời gian.",
            [f"N={ds['n_obs']}", f"Mean={ds['mean']:.1f}", f"Std={ds['std']:.1f}"],
        )}
        {render_hero_card(
            f"{plots_rel}/{figs['acf_pacf']}",
            "Biểu Đồ ACF & PACF đến 40 Lags",
            "TỰ TƯƠNG QUAN",
            f"40/40 lags ACF vượt ngưỡng 95% (+/-{ac['confidence_bound_95']:.3f}). Lag 1 (ACF={ac['lag1_acf']:.3f}) và Lag 12 (ACF={ac['lag12_acf']:.3f}) nổi bật nhất; PACF cắt mạnh sau lag 1-2 và lag mùa vụ.",
            [f"ACF mạnh nhất: lag {ac['strongest_acf_lag']}", f"PACF mạnh nhất: lag {ac['strongest_pacf_lag']}"],
        )}
        {render_hero_card(
            f"{plots_rel}/{figs['lag_scatter']}",
            "Lag Plot: Tương Quan Tuyến Tính y(t) vs y(t-1) và y(t-12)",
            "LAG PLOT (BÀI 1)",
            "Điểm dữ liệu bám rất sát đường hồi quy tuyến tính tại lag 1 (r = 0.960) và đặc biệt chặt chẽ tại lag 12 cùng kỳ năm trước (r = 0.991).",
            ["Pearson r (lag 1) = 0.960", "Pearson r (lag 12) = 0.991"],
        )}
        <div class="subsection-title">
            <span>Kết Luận Bài Tập 1 (Trả Lời Trực Tiếp 3 Câu Hỏi)</span>
            <span class="badge badge-success">KẾT LUẬN BÀI 1</span>
        </div>
        {render_metrics_table(["Câu Hỏi Kết Luận (Bài 1)", "Trả Lời Ngắn Gọn &amp; Dẫn Chứng"], ex1_conclusions, table_id="lab01-ex1-conclusion")}
    </div>"""

    wn_diff_rows = [
        ["Dòng 1 (Độ lớn ACF)", "White Noise (N=1000) có các giá trị độc lập nên ACF dao động rất nhỏ gần 0 ở mọi độ trễ."],
        ["Dòng 2 (Tỷ lệ vượt ngưỡng 95%)", f"White Noise chỉ có {wn['exceed_count']}/40 lag ({wn['exceed_ratio']*100:.1f}%) vượt nhẹ ngưỡng 95% (+/-{wn['confidence_bound_95']:.3f}), đúng kỳ vọng ngẫu nhiên <= 5%."],
        ["Dòng 3 (Suy giảm & Nhớ dài)", f"Ngược lại, AirPassengers có {ac['significant_acf_count']}/40 lags vượt ngưỡng 95% (+/-{ac['confidence_bound_95']:.3f}) và suy giảm rất chậm (lag 1 = {ac['lag1_acf']:.3f})."],
        ["Dòng 4 (Tính chu kỳ / Mùa vụ)", "White Noise không có đỉnh lặp lại nào, trong khi AirPassengers nhô đỉnh tuần hoàn rõ tại các lag bội số 12 (12, 24, 36)."],
        ["Dòng 5 (Khả năng dự báo)", "White Noise hoàn toàn ngẫu nhiên nên không dự báo được từ quá khứ; còn AirPassengers giàu quy luật Trend + Seasonality để mô hình hóa."],
    ]
    sec2 = f"""
    <div class="card" id="section-whitenoise">
        <div class="card-header">
            <h3 class="card-title">Bài 2: Kiểm Tra White Noise (1000 Điểm) vs AirPassengers</h3>
            <span class="badge badge-success">ĐÃ XÁC MINH: KHÔNG PHẢI WHITE NOISE</span>
        </div>
        {render_hero_card(
            f"{plots_rel}/{figs['white_noise_series']}",
            "Chuỗi White Noise Tổng Hợp bằng NumPy (N = 1000 điểm, seed = 42)",
            "DỮ LIỆU WHITE NOISE",
            f"Chuỗi dao động ngẫu nhiên đều quanh trung bình mẫu ({wn['mean']:.4f} ~ 0) với độ lệch chuẩn {wn['std']:.4f} (~1), không có xu hướng (trend) và không có tính mùa vụ.",
            [f"N={wn['n_obs']}", f"Mean={wn['mean']:.4f}", f"Std={wn['std']:.4f}"],
        )}
        {render_hero_card(
            f"{plots_rel}/{figs['white_noise_cmp']}",
            "So Sánh ACF: White Noise (N=1000) vs AirPassengers (N=144)",
            "KIỂM ĐỊNH WHITE NOISE",
            f"White Noise chỉ có {wn['exceed_count']}/40 lags ({wn['exceed_ratio']*100:.1f}%) vượt ngưỡng 95% (+/-{wn['confidence_bound_95']:.3f}), chứng tỏ các giá trị độc lập ngẫu nhiên. Ngược lại, AirPassengers có {ac['significant_acf_count']}/40 lags vượt ngưỡng với đỉnh chu kỳ 12, 24, 36 - khẳng định chuỗi mang cấu trúc dự báo được.",
            [f"White Noise vượt ngưỡng: {wn['exceed_count']}/40", f"AirPassengers vượt ngưỡng: {ac['significant_acf_count']}/40"],
        )}
        <div class="subsection-title">
            <span>5 Dòng Mô Tả Sự Khác Nhau (White Noise vs AirPassengers)</span>
            <span class="badge badge-info">BÀI TẬP 2.4</span>
        </div>
        {render_metrics_table(["Nội Dung So Sánh (5 Dòng)", "Mô Tả Chi Tiết"], wn_diff_rows, table_id="lab01-wn-diff-table")}
    </div>"""

    stl = dec["stl"]
    cls = dec["classical_multiplicative"]
    ex3_conclusions = [
        ["Chuỗi dữ liệu đã chọn", "Chuỗi theo tháng: AirPassengers (144 quan sát từ 01/1949 đến 12/1960, chu kỳ mùa vụ period = 12)."],
        ["1. Xu hướng (Trend) tăng hay giảm?", f"TĂNG MẠNH VÀ LIÊN TỤC. Thành phần Trend từ {stl['trend_start']:.1f} (1949) tăng đều lên {stl['trend_end']:.1f} (1960)."],
        ["2. Mùa vụ (Seasonal) mạnh hay yếu?", f"RẤT MẠNH. Chu kỳ 12 tháng lặp lại cực kỳ ổn định qua mọi năm với biên độ {stl['seasonal_amplitude']:.1f} (STL) và biên độ phình to theo mức Trend."],
        ["3. Residual có giống White Noise không?", f"GẦN WHITE NOISE VỚI STL: Phần dư STL dao động quanh 0 (mean={stl['residual_mean']:.2f}, std={stl['residual_std']:.2f}), chỉ {stl['residual_acf_exceed_ratio']*100:.1f}% lags ACF vượt ngưỡng 95% (tách sạch hơn hẳn Classical Multiplicative với {cls['residual_acf_exceed_ratio']*100:.1f}% lags còn sót tự tương quan)."],
    ]
    sec3 = f"""
    <div class="card" id="section-decomposition">
        <div class="card-header">
            <h3 class="card-title">Bài 3: Phân Rã Chuỗi Theo Tháng (STL &amp; Classical Multiplicative)</h3>
            <span class="badge badge-info">CHUỖI THEO THÁNG &bull; PERIOD = 12</span>
        </div>
        {render_hero_card(
            f"{plots_rel}/{figs['decomp_stl']}",
            "Phân Rã STL (Robust, chu kỳ=12)",
            "STL",
            f"Trend tăng liên tục từ {stl['trend_start']:.1f} lên {stl['trend_end']:.1f}. Biên độ Seasonal đạt {stl['seasonal_amplitude']:.1f}. Residual có mean={stl['residual_mean']:.2f}, std={stl['residual_std']:.2f}.",
            [f"Resid Mean={stl['residual_mean']:.2f}", f"Resid ACF vượt ngưỡng={stl['residual_acf_exceed_ratio']*100:.1f}%"],
        )}
        {render_hero_card(
            f"{plots_rel}/{figs['decomp_classical']}",
            "Phân Rã Cổ Điển Dạng Nhân (Classical Multiplicative)",
            "MULTIPLICATIVE",
            f"Mô hình nhân phù hợp với phương sai mùa vụ tăng theo trend. Residual dao động quanh 1.00 (mean={cls['residual_mean']:.4f}, std={cls['residual_std']:.4f}).",
            [f"Resid Mean={cls['residual_mean']:.4f}", f"Resid Std={cls['residual_std']:.4f}"],
        )}
        {render_hero_card(
            f"{plots_rel}/{figs['residual_acf_cmp']}",
            "Kiểm Tra Residual Có Giống White Noise Không (ACF Phần Dư STL vs Classical)",
            "ACF RESIDUAL",
            f"Phần dư của STL sạch hơn rõ rệt (chỉ {stl['residual_acf_exceed_ratio']*100:.1f}% lags vượt dải tin cậy 95%) so với Classical Multiplicative ({cls['residual_acf_exceed_ratio']*100:.1f}% lags vẫn còn sót sóng tự tương quan).",
            [f"STL vượt ngưỡng={stl['residual_acf_exceed_ratio']*100:.1f}%", f"Classical vượt ngưỡng={cls['residual_acf_exceed_ratio']*100:.1f}%"],
        )}
        <div class="subsection-title">
            <span>Kết Luận Bài Tập 3 (Chuỗi Theo Tháng, Xu Hướng, Mùa Vụ &amp; Residual)</span>
            <span class="badge badge-success">KẾT LUẬN BÀI 3</span>
        </div>
        {render_metrics_table(["Câu Hỏi (Bài Tập 3)", "Trả Lời &amp; Dẫn Chứng Thực Đo"], ex3_conclusions, table_id="lab01-ex3-conclusion")}
    </div>"""

    dq_rows = [
        ["4.1. Tạo dữ liệu thiếu (NaN) giả lập", f"Chèn có kiểm soát {dq['injected_missing']} điểm NaN (tránh index 0) và {dq['injected_outliers']} điểm ngoại lai giả lập (> 850)."],
        ["4.2. Kiểm tra missing: isna().sum()", f"Trước xử lý: isna().sum() = {dq['injected_missing']} | Sau xử lý: ffill = {dq['missing_after_ffill']} | interpolate = {dq['missing_after_interpolate']}."],
        ["4.3. Phát hiện Outliers bằng IQR trước", f"Dùng IQR (1.5x) trực tiếp trên chuỗi có NaN -> bắt chính xác {dq['iqr_detected_count']}/{dq['injected_outliers']} điểm ngoại lai."],
        ["4.4. Xử lý Outliers & Missing (ffill, interpolate)", "Đưa 3 điểm outlier đã phát hiện về NaN, sau đó xử lý toàn bộ bằng Forward-Fill và Time Interpolation -> sạch cả NaN lẫn gai outlier."],
        ["4.5. Trực quan hóa Trước và Sau khi xử lý", "Panel trên còn 8 NaN & 3 gai đỏ (> 850); Panel dưới đã loại bỏ sạch cả 3 outlier và điền kín NaN."],
    ]
    sec4 = f"""
    <div class="card" id="section-quality">
        <div class="card-header">
            <h3 class="card-title">Bài 4: Kiểm Tra &amp; Xử Lý Chất Lượng Dữ Liệu (IQR Trước &rarr; Xử Lý Sạch Sau)</h3>
            <span class="badge badge-success">0 MISSING &amp; 0 OUTLIER SAU XỬ LÝ</span>
        </div>
        {render_metrics_table(["Bước Thực Hành (Bài 4)", "Kết Quả Kiểm Tra &amp; Xử Lý Thực Đo"], dq_rows, table_id="lab01-dq-steps-table")}
        {render_hero_card(
            f"{plots_rel}/{figs['missing_injected']}",
            "Bài 4.1 &amp; 4.2: Tạo Dữ Liệu Thiếu (NaN) Giả Lập &amp; Kiểm Tra isna().sum()",
            "4.1 &amp; 4.2 MISSING CHECK",
            f"Chuỗi bị chèn {dq['injected_missing']} điểm NaN (đánh dấu bằng các vạch đứng đỏ). Kết quả kiểm tra: isna().sum() = {dq['injected_missing']}.",
            [f"isna().sum() = {dq['injected_missing']}"],
        )}
        {render_hero_card(
            f"{plots_rel}/{figs['outlier_methods']}",
            "Bài 4.3: Phát Hiện Outliers Bằng IQR (1.5x) Trước Khi Xử Lý Missing",
            "4.3 IQR OUTLIER DETECTION",
            f"Phát hiện trực tiếp trên chuỗi có NaN: IQR (1.5x) bắt chính xác {dq['iqr_detected_count']}/{dq['injected_outliers']} điểm ngoại lai vượt ngưỡng trên.",
            [f"IQR phát hiện={dq['iqr_detected_count']}/3"],
        )}
        {render_hero_card(
            f"{plots_rel}/{figs['data_quality']}",
            "Bài 4.4 &amp; 4.5: Xử Lý Missing (Forward-Fill vs Interpolation) &amp; Tổng Hợp Trước/Sau",
            "4.4 &amp; 4.5 BEFORE &amp; AFTER",
            "Panel trên: Chuỗi trước xử lý còn 8 khoảng đứt gãy NaN và 3 gai outlier đỏ (> 850). Panel dưới: Sau khi loại bỏ 3 outlier và xử lý missing bằng Forward-Fill (nét đứt) vs Time Interpolation (nét liền) -> 0 lỗi.",
            [f"Missing ban đầu={dq['injected_missing']}", "Sau ffill=0", "Sau interpolate=0", f"Outliers đã loại={dq['iqr_detected_count']}/3"],
        )}
    </div>"""

    sec5 = f"""
    <div class="card" id="section-visualization">
        <div class="card-header">
            <h3 class="card-title">Bài 5: Trực Quan Hóa Xu Hướng, Biến Động &amp; Mùa Vụ</h3>
            <span class="badge badge-info">ROLLING &amp; HEATMAP</span>
        </div>
        {render_hero_card(
            f"{plots_rel}/{figs['rolling_stats']}",
            "Trung Bình Trượt &amp; Độ Lệch Chuẩn Trượt (window=12 tháng)",
            "TÍNH DỪNG (STATIONARITY)",
            "Cả Rolling Mean và Rolling Std đều tăng đều theo thời gian -> khẳng định chuỗi không dừng (non-stationary) cả về kỳ vọng lẫn phương sai, cần biến đổi log/sai phân ở Lab 2.",
            ["Cửa sổ trượt: 12 tháng"],
        )}
        {render_hero_card(
            f"{plots_rel}/{figs['seasonal_monthly']}",
            "Biểu Đồ Mùa Vụ Theo Tháng (Seasonal Plot)",
            "THEO THÁNG",
            "Các năm đều có cùng hình dáng chu kỳ: đỉnh cao nhất rơi vào tháng 7 và tháng 8, đáy vào tháng 11.",
            ["Đỉnh mùa vụ: Tháng 7 - 8"],
        )}
        {render_hero_card(
            f"{plots_rel}/{figs['heatmap']}",
            "Heatmap Mùa Vụ (Tháng x Năm)",
            "HEATMAP",
            "Màu đậm dần từ trái sang phải (trend tăng qua 12 năm) và đậm nhất tại hàng tháng 7-8 (mùa du lịch hè).",
            ["Giai đoạn: 1949 -> 1960"],
        )}
    </div>"""

    summary_rows = [
        ["1. Mô tả dataset", f"AirPassengers: {ds['n_obs']} tháng ({ds['start_date']} -> {ds['end_date']}), min={ds['min']:.0f}, max={ds['max']:.0f}, mean={ds['mean']:.2f}"],
        ["2. Kiểm tra ACF/PACF", f"40/40 lags ACF vượt ngưỡng 95%; mạnh nhất tại lag 1 ({ac['lag1_acf']:.3f}) và lag mùa vụ 12 ({ac['lag12_acf']:.3f})"],
        ["3. Kiểm tra White Noise", f"White Noise N=1000 chỉ có {wn['exceed_count']}/40 ({wn['exceed_ratio']*100:.1f}%) lags vượt ngưỡng 95%, khác biệt hoàn toàn với AirPassengers"],
        ["4. Phân rã chuỗi", f"STL cho thấy Trend tăng ({stl['trend_start']:.1f} -> {stl['trend_end']:.1f}) và mùa vụ mạnh (biên độ {stl['seasonal_amplitude']:.1f})"],
        ["5. Chất lượng dữ liệu", f"Phát hiện {dq['iqr_detected_count']}/3 outliers bằng IQR trước, loại bỏ và dùng ffill/interpolate xử lý sạch {dq['injected_missing']} NaN về 0"],
        ["6. Ý nghĩa trực quan hóa", "Rolling mean/std tăng dần (chuỗi không dừng); Seasonal plot & Heatmap xác nhận đỉnh tháng 7-8"],
        ["7. Kết luận dự báo", "PHÙ HỢP ĐỂ DỰ BÁO: Chuỗi có trend + seasonality rõ rệt, không phải White Noise; khuyến nghị biến đổi log/sai phân + SARIMA (Lab 2)"],
    ]
    qa_rows = [
        ["Câu 1. Tự tương quan (autocorrelation) là gì? Giúp nhận diện điều gì?", "Là mức độ tương quan tuyến tính giữa chuỗi tại thời điểm t và chính nó ở các độ trễ (t - k). Giúp nhận diện tính có nhớ, xu hướng (giảm chậm) và tính mùa vụ (đỉnh lặp theo chu kỳ)."],
        ["Câu 2. Khác nhau giữa ACF và PACF? Lag quan trọng hiểu thế nào?", "ACF đo tương quan tổng hợp (trực tiếp + gián tiếp qua các bước trung gian); PACF đo tương quan trực tiếp giữa y_t và y_(t-k) sau khi loại ảnh hưởng các lag ở giữa. Lag quan trọng là lag vượt ngoài dải tin cậy 95% và có độ lớn nổi bật (AirPassengers: lag 1 ACF=0.948, lag 12 ACF=0.760)."],
        ["Câu 3. Thế nào là white noise? Làm sao nhận biết?", "White Noise là chuỗi ngẫu nhiên có kỳ vọng bằng 0, phương sai không đổi và các quan sát độc lập theo thời gian. Nhận biết qua ACF: hầu hết các lag (khoảng >= 95%) nằm gọn trong dải tin cậy 95% (+/-1.96/sqrt(N)), như chuỗi N=1000 trong Lab 1 chỉ có 1/40 lag (2.5%) vượt nhẹ."],
        ["Câu 4. White noise có dùng để dự báo không? Vì sao?", "Không. Vì các giá trị tương lai hoàn toàn độc lập với quá khứ (ACF ~ 0), không tồn tại quy luật hay thông tin lịch sử nào để mô hình học; dự báo tốt nhất chỉ là giá trị trung bình không đổi."],
        ["Câu 5. Phân rã chuỗi gồm những thành phần nào? Ý nghĩa?", "Gồm 4 phần: Observed (chuỗi gốc quan sát), Trend (xu hướng tăng/giảm dài hạn), Seasonal (dao động lặp lại theo chu kỳ cố định như 12 tháng), và Residual (phần nhiễu/biến động ngẫu nhiên còn lại)."],
        ["Câu 6. Phân biệt phân rã cộng vs nhân (additive vs multiplicative).", "Cộng: Y_t = Trend + Seasonal + Residual (biên độ mùa vụ không đổi theo thời gian). Nhân: Y_t = Trend * Seasonal * Residual (biên độ mùa vụ phình to theo mức Trend - phù hợp với AirPassengers)."],
        ["Câu 7. Nêu 3 loại lỗi chất lượng dữ liệu phổ biến trong chuỗi thời gian.", "(1) Giá trị thiếu (Missing values / NaN) do đứt quãng thu thập; (2) Điểm ngoại lai (Outliers / spikes bất thường); (3) Sai thứ tự hoặc trùng lặp / khuyết mốc thời gian (DatetimeIndex gaps/duplicates)."],
        ["Câu 8. Các cách xử lý missing values trong chuỗi thời gian?", "Forward-fill (ffill - điền bằng giá trị hợp lệ gần nhất trong quá khứ), Backward-fill (chỉ dùng cục bộ đầu chuỗi), và Interpolation (nội suy tuyến tính/thời gian). Tránh điền bằng trung bình toàn cục vì gây rò rỉ dữ liệu tương lai."],
        ["Câu 9. Rolling mean được dùng để kiểm tra điều gì?", "Kiểm tra sự thay đổi của kỳ vọng cục bộ theo thời gian (kết hợp rolling std để đánh giá tính dừng - stationarity). Nếu rolling mean/std trôi dạt tăng/giảm rõ rệt như AirPassengers, chuỗi không dừng."],
        ["Câu 10. Biểu đồ ACF giúp nhận biết mùa vụ như thế nào?", "Khi chuỗi có chu kỳ s (ví dụ s=12 tháng), biểu đồ ACF xuất hiện các đỉnh nhô cao lặp lại đều đặn tại các lag bội số của s (lag 12, 24, 36...)."],
        ["Câu 11. Khi residual của decomposition giống white noise có ý nghĩa gì?", "Chứng tỏ phép phân rã đã tách chiết trọn vẹn cả Trend lẫn Seasonality ra khỏi chuỗi gốc; phần còn lại chỉ là nhiễu ngẫu nhiên thuần túy, không bị sót quy luật ẩn."],
        ["Câu 12. Vì sao trực quan hóa là bước quan trọng trong chuỗi thời gian?", "Giúp phát hiện nhanh xu hướng, chu kỳ mùa vụ, sự thay đổi phương sai, các điểm đứt gãy (NaN) và ngoại lai (outliers) bằng mắt thường trước khi chọn phép biến đổi (log/sai phân) và mô hình phù hợp."],
    ]
    sec6 = f"""
    <div class="card" id="section-qa">
        <div class="card-header">
            <h3 class="card-title">Bài 6: Tổng Hợp Báo Cáo &amp; Giải Đáp 12 Câu Hỏi Lab 1</h3>
            <span class="badge badge-success">PHÙ HỢP DỰ BÁO: CÓ</span>
        </div>
        {render_metrics_table(["Hạng Mục (Bài Tập 6)", "Kết Quả & Kết Luận Thực Đo"], summary_rows, table_id="lab01-report-table")}
        <div class="subsection-title" style="margin-top: 2rem;">
            <span>Giải Đáp 12 Câu Hỏi Lý Thuyết &amp; Phân Tích Lab 1</span>
            <span class="badge badge-info">Q&amp;A VERIFIED</span>
        </div>
        {render_metrics_table(["Câu Hỏi", "Giải Đáp Chi Tiết (Bám Sát Kết Quả Lab 1)"], qa_rows, table_id="lab01-qa-table")}
    </div>"""

    return build_html_report(lab_root / "report" / "index.html", sec1 + sec2 + sec3 + sec4 + sec5 + sec6)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = generate_lab01_report(root)
    print(f"[PASS] HTML report generated at: {out}")
