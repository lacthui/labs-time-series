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
    "project_name": "Lab 2 - AirPassengers (ADF, ARIMA & SARIMA)",
    "title": "Báo Cáo Thực Hành - Lab 2: Kiểm Định ADF, ARIMA & SARIMA (AirPassengers)",
    "subtitle": "Dataset: AirPassengers (airline-passengers.csv) | EDA, ADF, Sai phân (TH1 d=2 vs TH2 d=1, D=1, s=12), ACF/PACF, ARIMA & SARIMA",
    "author": "Time-Series Lab Team",
    "python_ver": "Python >=3.10 (Tested 3.13)",
    "framework_ver": "pandas + statsmodels + matplotlib",
    "dataset_info": "AirPassengers airline-passengers.csv (144 tháng)",
    "test_passed": "25/25 Pytest Passed",
    "primary_metric": "ARIMA vs SARIMA | Chronological 80/20",
    "footer_org": "Lab 2 Technical Report - AirPassengers (airline-passengers.csv)",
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
    {"num": "01", "title": "Bài 1. EDA", "desc": "Khám phá AirPassengers, xu hướng & mùa vụ", "anchor": "#section-eda"},
    {"num": "02", "title": "Bài 2. ADF gốc", "desc": "Kiểm định ADF chuỗi gốc & ngưỡng tới hạn", "anchor": "#section-adf"},
    {"num": "03", "title": "Bài 3. Sai phân", "desc": "TH1 (d=2) vs TH2 (d=1, D=1, s=12)", "anchor": "#section-features"},
    {"num": "04", "title": "Bài 4. ACF/PACF", "desc": "Đọc độ trễ & chọn 2 mô hình mỗi TH", "anchor": "#section-acf"},
    {"num": "05", "title": "Bài 5. Mô hình", "desc": "TH1 (ARIMA d=2) vs TH2 (SARIMA) & 9 câu", "anchor": "#section-models"},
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
    if img_path.startswith(("../outputs/", "../notebooks/assets/", "assets/")):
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
        body {{ font-family: var(--font-sans); background-color: var(--primary-bg); color: var(--text-dark); line-height: 1.65; padding: 1.75rem 1rem; }}
        .container {{ width: 96%; max-width: 1440px; margin: 0 auto; }}
        header {{ background: linear-gradient(135deg, #1e3a8a 0%, #0369a1 100%); color: #ffffff; padding: 2.5rem 2.25rem; border-radius: 16px; margin-bottom: 2.25rem; box-shadow: var(--shadow-lg); border-bottom: 4px solid var(--accent); }}
        header h1 {{ font-size: 2rem; font-weight: 800; margin-bottom: 0.5rem; letter-spacing: -0.02em; }}
        header h2 {{ font-size: 1.15rem; font-weight: 400; opacity: 0.92; margin-bottom: 1.5rem; }}
        .meta-badges {{ display: flex; flex-wrap: wrap; gap: 0.6rem; }}
        .badge {{ display: inline-flex; align-items: center; background: rgba(255, 255, 255, 0.18); padding: 0.35rem 0.9rem; border-radius: 9999px; font-size: 0.84rem; font-weight: 500; border: 1px solid rgba(255, 255, 255, 0.28); }}
        .badge-success {{ background: #dcfce7; color: #15803d; border: 1px solid #86efac; font-weight: 600; }}
        .badge-info {{ background: #dbeafe; color: #1e40af; border: 1px solid #bfdbfe; font-weight: 600; }}
        .badge-warn {{ background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; font-weight: 600; }}
        .card {{ background: var(--card-bg); border-radius: 14px; border: 1px solid var(--border); padding: 1.6rem 1.85rem; margin-bottom: 2rem; box-shadow: var(--shadow); scroll-margin-top: 2rem; }}
        .card p {{ margin-bottom: 0.9rem; color: #1e293b; font-size: 0.95rem; line-height: 1.7; }}
        .card p:last-child {{ margin-bottom: 0; }}
        .card-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.25rem; padding-bottom: 0.9rem; border-bottom: 1px solid var(--border); gap: 0.75rem; flex-wrap: wrap; }}
        .card-title {{ font-size: 1.35rem; font-weight: 800; color: var(--primary); }}
        .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 1rem; margin: 1rem 0 1.5rem; }}
        .kpi-card {{ background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%); border: 1px solid var(--border); border-left: 4px solid var(--accent); border-radius: 12px; padding: 1.1rem 1.25rem; box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04); }}
        .kpi-card.kpi-green {{ border-left-color: #059669; }}
        .kpi-card.kpi-amber {{ border-left-color: #d97706; }}
        .kpi-card.kpi-teal {{ border-left-color: #0d9488; }}
        .kpi-label {{ font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text-muted); margin-bottom: 0.35rem; }}
        .kpi-value {{ font-size: 1.45rem; font-weight: 800; color: var(--text-dark); font-variant-numeric: tabular-nums; margin-bottom: 0.25rem; }}
        .kpi-sub {{ font-size: 0.8rem; color: var(--secondary); line-height: 1.45; }}
        .qa-list {{ display: grid; gap: 0.85rem; margin-top: 1rem; }}
        .qa-item {{ background: #f8fafc; border: 1px solid #e2e8f0; border-left: 4px solid #0284c7; border-radius: 10px; padding: 1rem 1.2rem; }}
        .qa-question {{ font-size: 0.94rem; font-weight: 700; color: var(--primary); margin-bottom: 0.4rem; display: flex; align-items: baseline; gap: 0.55rem; }}
        .qa-num {{ display: inline-flex; align-items: center; justify-content: center; min-width: 24px; height: 24px; padding: 0 0.35rem; border-radius: 6px; background: #1e3a8a; color: #ffffff; font-size: 0.75rem; font-weight: 700; font-family: var(--font-mono); }}
        .qa-answer {{ font-size: 0.9rem; color: #334155; line-height: 1.65; margin-left: 2rem; }}
        .pipeline-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.85rem; margin-top: 1rem; }}
        @media (max-width: 960px) {{ .pipeline-grid {{ grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); }} }}
        .pipeline-card {{ display: block; text-decoration: none; border-radius: 12px; padding: 1.1rem 1rem; transition: transform 0.2s ease, box-shadow 0.2s ease; box-shadow: 0 2px 6px rgba(0,0,0,0.05); }}
        .pipeline-card:hover {{ transform: translateY(-3px); box-shadow: 0 10px 18px -4px rgba(0,0,0,0.12); }}
        .pipeline-card-header {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.55rem; }}
        .pipeline-number {{ width: 28px; height: 28px; color: #ffffff; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center; font-weight: 800; font-size: 0.78rem; }}
        .pipeline-title {{ font-size: 0.94rem; font-weight: 800; margin-bottom: 0.3rem; }}
        .pipeline-desc {{ font-size: 0.78rem; line-height: 1.4; font-weight: 500; }}
        .subsection-title {{ font-size: 1.1rem; font-weight: 700; color: var(--primary); margin: 1.75rem 0 0.9rem; padding-bottom: 0.4rem; border-bottom: 1px dashed var(--border); display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; }}
        .image-card {{ background: #ffffff; border: 1px solid var(--border); border-radius: 12px; overflow: hidden; margin: 1.4rem 0 1.8rem; box-shadow: 0 2px 8px rgba(0,0,0,0.04); }}
        .image-card-img-wrap {{ position: relative; background: #fbfcfe; border-bottom: 1px solid var(--border); cursor: zoom-in; text-align: center; padding: 0.5rem; }}
        .image-card img {{ width: 100%; height: auto; max-height: none; object-fit: contain; display: block; margin: 0 auto; }}
        .zoom-hint {{ position: absolute; bottom: 10px; right: 10px; background: rgba(15,23,42,0.75); color: #ffffff; font-size: 0.75rem; font-weight: 600; padding: 0.25rem 0.65rem; border-radius: 6px; opacity: 0; transition: opacity 0.2s ease; pointer-events: none; }}
        .image-card:hover .zoom-hint {{ opacity: 1; }}
        .image-card-caption {{ padding: 1.05rem 1.25rem; flex: 1; display: flex; flex-direction: column; }}
        .image-card-header {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.45rem; gap: 0.5rem; }}
        .image-card-title {{ font-size: 0.98rem; font-weight: 700; color: var(--text-dark); }}
        .image-card-takeaway {{ font-size: 0.87rem; color: var(--secondary); margin-bottom: 0.7rem; line-height: 1.55; flex: 1; }}
        .image-card-footer {{ display: flex; flex-wrap: wrap; gap: 0.85rem; padding-top: 0.55rem; border-top: 1px solid #f1f5f9; font-size: 0.76rem; color: var(--text-muted); }}
        .grid-2col {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 1.25rem; margin: 1.1rem 0 1.4rem; }}
        .grid-3col {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.15rem; margin: 1.1rem 0 1.4rem; }}
        @media (max-width: 960px) {{ .grid-2col, .grid-3col {{ grid-template-columns: 1fr; }} }}
        .table-responsive {{ overflow-x: auto; border-radius: 10px; border: 1px solid var(--border); margin: 1.25rem 0; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 0.94rem; text-align: left; font-variant-numeric: tabular-nums; }}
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


def main() -> None:
    from report_sections import build_sections

    lab_root = Path(__file__).resolve().parent.parent
    summary = json.loads((lab_root / "outputs" / "published" / "lab02" / "metrics" / "summary.json").read_text(encoding="utf-8"))
    sections = build_sections(
        summary,
        render_metrics_table,
        _render_single_image_card,
        render_data_integrity_section,
        duo=render_duo_cards,
        code_drawer=render_code_drawer,
    )
    sarima_air = next(
        m for m in summary["models"]
        if m["dataset"] == "airpassengers" and m["model_name"] == "SARIMA(1, 1, 1)x(1, 1, 1, 12)"
    )
    config = {
        **PROJECT_CONFIG,
        "primary_metric": f"TH2 Nâng cao {sarima_air['model_name']}: RMSE {sarima_air['RMSE']} | MAPE {sarima_air['MAPE']}%",
    }
    output = build_html_report(lab_root / "report" / "index.html", sections, config)
    print(f"[INFO] HTML report generated at: {output}")


if __name__ == "__main__":
    main()
