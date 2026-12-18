"""Generate 100% v3.1 Dual-Season 10 m Executive Analytical Reports (HTML, DOCX, XLSX).

Reads ONLY v3.1 files:
  - outputs/metrics/kharif_test20_metrics.csv
  - outputs/metrics/summer_test20_metrics.csv
  - outputs/metrics/season_attribution_metrics.csv
  - outputs/metrics/mandya_seasonal_area_stats.csv
"""

from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"


def _img_b64(path: Path) -> str:
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _df_to_styled_html(df: pd.DataFrame) -> str:
    fmt = df.copy()
    for col in fmt.columns:
        if pd.api.types.is_float_dtype(fmt[col]):
            fmt[col] = fmt[col].map(lambda v: f"{v:.4f}" if pd.notna(v) else "")
    return fmt.to_html(index=False, classes="data-table", border=0)


def _generate_v31_comparison_chart(kh_df: pd.DataFrame, su_df: pd.DataFrame, out_png: Path) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    kh_b = kh_df[kh_df["task"] == "binary"].copy()
    su_b = su_df[su_df["task"] == "binary"].set_index("model")
    labels = [m.replace("Prithvi-EO-2.0-600M + ", "Prithvi+").replace(" + Prithvi Fusion", "") for m in kh_b["model"]]
    y = np.arange(len(labels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    ax.barh(y - h / 2, kh_b["kappa"], h, label="Kharif Binary Kappa", color="#059669")
    ax.barh(y + h / 2, [float(su_b.loc[m, "kappa"]) if m in su_b.index else 0.0 for m in kh_b["model"]], h, label="Summer Binary Kappa", color="#D97706")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8.5, color="#0F172A")
    ax.set_xlabel("Cohen's Kappa (Validation)", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_title("Dual-Season v3.1 Validation Kappa — All 9 Models (Binary)", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, 0.92); ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.invert_yaxis(); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")
    plt.tight_layout(); plt.savefig(out_png, dpi=300, facecolor="white"); plt.close(fig)


def build_excel_report(kh_df: pd.DataFrame, su_df: pd.DataFrame, tw_df: pd.DataFrame, area_df: pd.DataFrame, sa_df: pd.DataFrame, out_xlsx: Path) -> None:
    from openpyxl.styles import Font, PatternFill

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        sheets = [
            ("Kharif_Validation", kh_df),
            ("Summer_Validation", su_df),
            ("TWDTW_Sensor_Ablation", tw_df),
            ("Mandya_10m_Area_Stats", area_df),
            ("Season_Attribution", sa_df),
        ]
        hdr_fill = PatternFill(start_color="065F46", end_color="065F46", fill_type="solid")
        hdr_font = Font(color="FFFFFF", bold=True)
        for name, df in sheets:
            df.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.fill = hdr_fill; cell.font = hdr_font


def _add_styled_docx_table(doc: Any, df: pd.DataFrame) -> None:
    from docx.oxml import OxmlElement, parse_xml
    from docx.oxml.ns import nsdecls
    from docx.shared import Pt, RGBColor

    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    for j, col in enumerate(df.columns):
        c = table.rows[0].cells[j]; c.text = str(col)
        c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="065F46"/>'))
        for p in c.paragraphs:
            for r in p.runs:
                r.bold = True; r.font.size = Pt(7.5); r.font.color.rgb = RGBColor(255, 255, 255)
    for i, (_, row) in enumerate(df.iterrows()):
        cells = table.add_row().cells
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, col in enumerate(df.columns):
            val = row[col]
            cells[j].text = f"{val:.4f}" if isinstance(val, float) and pd.notna(val) else ("" if pd.isna(val) else str(val))
            cells[j]._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg}"/>'))
            for p in cells[j].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(7.2)
        table.rows[-1]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def build_docx_report(kh_df: pd.DataFrame, su_df: pd.DataFrame, tw_df: pd.DataFrame, area_df: pd.DataFrame, sa_df: pd.DataFrame, chart_png: Path, out_docx: Path) -> None:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.55); sec.bottom_margin = Inches(0.55)
        sec.left_margin = Inches(0.5); sec.right_margin = Inches(0.5)

    t = doc.add_heading("Mandya Dual-Season 10 m Crop Classification — v3.1 Analytical Report", level=0)
    for r in t.runs:
        r.font.color.rgb = RGBColor(6, 95, 70)
    doc.add_paragraph(
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Dual-Season v3.1 (Kharif Jul–Dec & Summer Jan–May) | "
        "Mandya 10 m EPSG:32643 | Strict Validation Set"
    ).runs[0].font.size = Pt(9.5)

    cols = [c for c in ["model", "task", "oa", "macro_f1", "weighted_f1", "sugarcane_f1", "roc_auc", "kappa"] if c in kh_df.columns]
    doc.add_heading("1. Kharif (Jul–Dec) Validation Benchmark — All 9 Models", level=1)
    _add_styled_docx_table(doc, kh_df[cols])

    doc.add_heading("2. Summer (Jan–May) Validation Benchmark — All 9 Models", level=1)
    _add_styled_docx_table(doc, su_df[cols])

    doc.add_heading("3. TWDTW Sensor Ablation (S1 Only vs. S2 Only vs. S1+S2)", level=1)
    _add_styled_docx_table(doc, tw_df[[c for c in ["season", "model", "task", "oa", "macro_f1", "weighted_f1", "sugarcane_f1", "roc_auc", "kappa"] if c in tw_df.columns]])

    doc.add_heading("4. Mandya 10 m Dual-Season & Combined 3-Category Area Breakdown", level=1)
    _add_styled_docx_table(doc, area_df)

    doc.add_heading("5. Season Attribution & Validation Charts (300 DPI)", level=1)
    _add_styled_docx_table(doc, sa_df)
    if chart_png.exists():
        doc.add_picture(str(chart_png), width=Inches(6.9))

    doc.save(out_docx)


def build_html_report(kh_df: pd.DataFrame, su_df: pd.DataFrame, tw_df: pd.DataFrame, area_df: pd.DataFrame, sa_df: pd.DataFrame, chart_png: Path, out_html: Path) -> None:
    kh_top_b = kh_df[kh_df["task"] == "binary"].sort_values("kappa", ascending=False).iloc[0]
    su_top_b = su_df[su_df["task"] == "binary"].sort_values("kappa", ascending=False).iloc[0]
    tw_best_b = tw_df[tw_df["task"] == "binary"].sort_values("kappa", ascending=False).iloc[0]
    tw_best_m = tw_df[tw_df["task"] == "multiclass"].sort_values("kappa", ascending=False).iloc[0]
    comb_df = area_df[area_df["section"] == "combined_3cat"]
    tot_ha = float(comb_df["area_ha"].sum()) if not comb_df.empty else 0.0
    chart_b64 = _img_b64(chart_png)
    cols = [c for c in ["model", "task", "oa", "macro_f1", "weighted_f1", "sugarcane_f1", "roc_auc", "kappa"] if c in kh_df.columns]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><title>Mandya v3.1 Dual-Season 10 m Analytical Report</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; background:#F8FAFC; color:#0F172A; margin:0; padding:24px; }}
  .container {{ max-width:1180px; margin:auto; background:#FFFFFF; padding:28px; border-radius:14px; box-shadow:0 8px 28px rgba(15,23,42,0.08); }}
  .hero {{ background:linear-gradient(125deg,#064E3B,#0D9488,#0284C7); color:#FFFFFF; padding:22px 26px; border-radius:12px; margin-bottom:22px; }}
  .hero h1 {{ margin:0 0 6px 0; font-size:24px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin-bottom:22px; }}
  .kpi {{ background:#F8FAFC; border:1px solid #E2E8F0; border-top:4px solid #059669; border-radius:10px; padding:12px 14px; }}
  .kpi .lbl {{ font-size:11px; text-transform:uppercase; color:#475569; font-weight:700; }}
  .kpi .val {{ font-size:22px; font-weight:800; color:#0F172A; margin:4px 0; }}
  .kpi .sub {{ font-size:11.5px; color:#334155; }}
  h2 {{ color:#065F46; border-bottom:2px solid #E2E8F0; padding-bottom:6px; margin-top:26px; font-size:17px; }}
  .data-table {{ width:100%; border-collapse:collapse; font-size:12px; margin-top:8px; }}
  .data-table th {{ background:#065F46; color:#FFFFFF; padding:7px 8px; text-align:left; }}
  .data-table td {{ padding:6px 8px; border-bottom:1px solid #E2E8F0; }}
  .data-table tr:nth-child(even) td {{ background:#F8FAFC; }}
  .fig-box img {{ width:100%; max-width:920px; border:1px solid #E2E8F0; border-radius:8px; margin-top:10px; }}
</style>
</head>
<body>
<div class="container">
  <div class="hero">
    <h1>Mandya Dual-Season 10 m Crop Classification — v3.1 Validation Report</h1>
    <div>Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} • Kharif (Jul–Dec) &amp; Summer (Jan–May) • 10 m EPSG:32643 • All 9 Models</div>
  </div>
  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">Best Kharif Validation</div><div class="val">OA {kh_top_b['oa']:.3f} | κ {kh_top_b['kappa']:.3f}</div><div class="sub">{kh_top_b['model']}</div></div>
    <div class="kpi" style="border-top-color:#D97706;"><div class="lbl">Best Summer Validation</div><div class="val">OA {su_top_b['oa']:.3f} | κ {su_top_b['kappa']:.3f}</div><div class="sub">{su_top_b['model']}</div></div>
    <div class="kpi" style="border-top-color:#2563EB;"><div class="lbl">Best TWDTW S1+S2 Kappa</div><div class="val">{tw_best_b['kappa']:.3f} Bin / {tw_best_m['kappa']:.3f} MC</div><div class="sub">{tw_best_b['season'].title()} Binary &amp; Multiclass</div></div>
    <div class="kpi" style="border-top-color:#7C3AED;"><div class="lbl">Mandya 10 m Classified Area</div><div class="val">{tot_ha:,.0f} ha</div><div class="sub">10 m × 10 m (0.01 ha/px)</div></div>
  </div>
  <h2>1. Kharif (Jul–Dec) Validation Benchmark — All 9 Models</h2>
  {_df_to_styled_html(kh_df[cols])}
  <h2>2. Summer (Jan–May) Validation Benchmark — All 9 Models</h2>
  {_df_to_styled_html(su_df[cols])}
  <h2>3. TWDTW Sensor Ablation (S1 Only vs. S2 Only vs. S1+S2)</h2>
  {_df_to_styled_html(tw_df[[c for c in ["season", "model", "task", "oa", "macro_f1", "weighted_f1", "sugarcane_f1", "roc_auc", "kappa"] if c in tw_df.columns]])}
  <h2>4. Mandya 10 m Dual-Season Area Breakdown (Kharif, Summer &amp; Combined 3-Category)</h2>
  {_df_to_styled_html(area_df)}
  <h2>5. Season Attribution &amp; Validation Charts (300 DPI)</h2>
  {_df_to_styled_html(sa_df)}
  {f'<div class="fig-box"><img src="{chart_b64}" alt="v3.1 Dual-Season Kappa"></div>' if chart_b64 else ''}
</div>
</body>
</html>"""
    out_html.write_text(html, encoding="utf-8")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    kh_df = pd.read_csv(METRICS_DIR / "kharif_test20_metrics.csv")
    su_df = pd.read_csv(METRICS_DIR / "summer_test20_metrics.csv")
    sa_df = pd.read_csv(METRICS_DIR / "season_attribution_metrics.csv")
    area_df = pd.read_csv(METRICS_DIR / "mandya_seasonal_area_stats.csv")
    tw_df = pd.concat([kh_df[kh_df["model"].str.startswith("TWDTW")], su_df[su_df["model"].str.startswith("TWDTW")]], ignore_index=True)

    chart_png = FIGURES_DIR / "fig_v31_dual_season_kappa.png"
    _generate_v31_comparison_chart(kh_df, su_df, chart_png)

    out_xlsx = REPORTS_DIR / "Mandya_All_Models_Metrics.xlsx"
    out_html = REPORTS_DIR / "Mandya_All_Models_Analytical_Report.html"
    out_docx = REPORTS_DIR / "Mandya_All_Models_Analytical_Report.docx"
    build_excel_report(kh_df, su_df, tw_df, area_df, sa_df, out_xlsx)
    build_html_report(kh_df, su_df, tw_df, area_df, sa_df, chart_png, out_html)
    build_docx_report(kh_df, su_df, tw_df, area_df, sa_df, chart_png, out_docx)

    html_txt = out_html.read_text(encoding="utf-8")
    html_no_b64 = html_txt.split("data:image/png;base64,")[0]
    for must_have in ("Kharif", "Summer", "10 m", "0.651"):
        assert must_have in html_no_b64, f"Missing required text '{must_have}' in HTML report"
    for must_not in ("3245", "3,245", "401,020", "Holdout", "holdout"):
        assert must_not not in html_no_b64, f"Found stale text '{must_not}' in HTML report"

    print(f"Generated {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")
    print(f"Generated {out_xlsx} ({out_xlsx.stat().st_size / 1024:.1f} KB)")
    print(f"Generated {out_docx} ({out_docx.stat().st_size / 1024:.1f} KB)")
    print("VERIFIED: All assertions passed (zero stale v2 or Holdout strings).")


if __name__ == "__main__":
    main()
