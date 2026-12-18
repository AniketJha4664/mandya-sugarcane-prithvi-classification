"""Generate Executive Analytical Reports (Self-Contained HTML + Multi-Sheet Excel).

Outputs in outputs/reports/:
  - Mandya_All_Models_Analytical_Report.html (print-to-PDF executive report with embedded charts)
  - Mandya_All_Models_Metrics.xlsx (multi-sheet formatted Excel workbook)
"""

from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"


def _img_b64(path: Path) -> str:
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _df_to_styled_html(df: pd.DataFrame, max_rows: int | None = None) -> str:
    sub = df.head(max_rows) if max_rows else df
    fmt_df = sub.copy()
    for col in fmt_df.columns:
        if pd.api.types.is_float_dtype(fmt_df[col]):
            fmt_df[col] = fmt_df[col].map(lambda v: f"{v:.4f}" if pd.notna(v) else "")
    return fmt_df.to_html(index=False, classes="data-table", border=0)


def build_excel_report(
    ov_df: pd.DataFrame,
    pc_df: pd.DataFrame,
    tw_df: pd.DataFrame,
    area_df: pd.DataFrame,
    out_xlsx: Path,
) -> None:
    from openpyxl.styles import Font, PatternFill

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        sheets = [
            ("Overall_Comparison", ov_df),
            ("Per_Crop_Report", pc_df),
            ("TWDTW_Sensor_Ablation", tw_df),
            ("Mandya_Area_Stats", area_df),
        ]
        hdr_fill = PatternFill(start_color="065F46", end_color="065F46", fill_type="solid")
        hdr_font = Font(color="FFFFFF", bold=True)

        for name, df in sheets:
            df.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.fill = hdr_fill
                cell.font = hdr_font
            for col in ws.columns:
                max_len = max([len(str(c.value or "")) for c in col] + [10])
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 46)


def build_html_report(
    ov_df: pd.DataFrame,
    pc_df: pd.DataFrame,
    tw_df: pd.DataFrame,
    area_df: pd.DataFrame,
    out_html: Path,
) -> None:
    top_bin = ov_df[ov_df["task"] == "binary"].sort_values("sugarcane_f1", ascending=False).iloc[0]
    top_mc = ov_df[ov_df["task"] == "multiclass"].sort_values("oa", ascending=False).iloc[0]

    fig_cm_b64 = _img_b64(FIGURES_DIR / "fig_test20_confusion.png")
    fig_f1_b64 = _img_b64(FIGURES_DIR / "fig_test20_per_crop_f1.png")
    fig_shap_b64 = _img_b64(FIGURES_DIR / "fig4_shap_feature_importance.png")

    top_mc_name = str(top_mc["model"])
    pc_top = pc_df[pc_df["model"] == top_mc_name].drop(columns=["model"])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Mandya &amp; Karnataka Crop Classification — Complete Analytical Report</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');
  body {{ font-family: 'Plus Jakarta Sans', -apple-system, sans-serif; color: #0F172A; background: #F8FAFC; margin: 0; padding: 32px; }}
  .container {{ max-width: 1180px; margin: 0 auto; background: #FFFFFF; padding: 36px 42px; border-radius: 16px; box-shadow: 0 10px 30px rgba(15,23,42,0.08); }}
  .hero {{ background: linear-gradient(125deg, #061A23 0%, #065F46 52%, #0284C7 100%); color: #FFFFFF; padding: 26px 30px; border-radius: 14px; margin-bottom: 24px; }}
  .hero h1 {{ margin: 0 0 8px 0; font-size: 24px; font-weight: 800; }}
  .hero p {{ margin: 0; opacity: 0.92; font-size: 13.5px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 26px; }}
  .kpi {{ background: #F8FAFC; border: 1px solid #E2E8F0; border-top: 4px solid #059669; border-radius: 12px; padding: 14px 16px; }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; font-weight: 700; color: #475569; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 24px; font-weight: 800; color: #0F172A; margin: 6px 0 4px 0; }}
  .kpi .sub {{ font-size: 11.5px; color: #334155; }}
  h2 {{ font-size: 18px; color: #065F46; border-bottom: 2px solid #E2E8F0; padding-bottom: 6px; margin-top: 28px; }}
  .data-table {{ width: 100%; border-collapse: collapse; margin: 12px 0 20px 0; font-size: 12px; }}
  .data-table th {{ background: #0F172A; color: #FFFFFF; text-align: left; padding: 8px 10px; font-weight: 700; }}
  .data-table td {{ padding: 7px 10px; border-bottom: 1px solid #E2E8F0; }}
  .data-table tr:nth-child(even) {{ background: #F8FAFC; }}
  .fig-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 12px; }}
  .fig-box {{ border: 1px solid #E2E8F0; border-radius: 10px; padding: 10px; background: #FFFFFF; text-align: center; }}
  .fig-box img {{ max-width: 100%; height: auto; }}
  .fig-cap {{ font-size: 11.5px; color: #475569; margin-top: 6px; font-weight: 600; }}
  @media print {{ body {{ background: #FFFFFF; padding: 0; }} .container {{ box-shadow: none; padding: 12px; }} }}
</style>
</head>
<body>
<div class="container">
  <div class="hero">
    <h1>Mandya &amp; Karnataka Geo-AI Crop Classification — Executive Analytical Report</h1>
    <p>Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} &bull; 16,228 GT Polygons (80% Spatial Train / 20% Locked Holdout N=3,245) &bull; Sentinel-1 + Sentinel-2 + Prithvi-EO-2.0-600M + NDMI/NBR + Soil/Weather/Command Area</p>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">Best Binary Sugarcane F1</div><div class="val">{top_bin['sugarcane_f1']:.4f}</div><div class="sub">{top_bin['model']} (ROC-AUC {top_bin['roc_auc']:.4f})</div></div>
    <div class="kpi"><div class="lbl">Best 24-Class Holdout OA</div><div class="val">{top_mc['oa']:.4f}</div><div class="sub">{top_mc['model']} (Weighted-F1 {top_mc['weighted_f1']:.4f})</div></div>
    <div class="kpi"><div class="lbl">Best 24-Class Macro-F1</div><div class="val">{ov_df[ov_df['task']=='multiclass']['macro_f1'].max():.4f}</div><div class="sub">OvR ROC-AUC {top_mc['roc_auc']:.4f} | Kappa {top_mc['kappa']:.4f}</div></div>
    <div class="kpi"><div class="lbl">Mandya 100m Ag Mask</div><div class="val">401,020 ha</div><div class="sub">Binary Sugarcane: 34,561 ha (8.62%)</div></div>
  </div>

  <h2>1. All 8 Models — Locked 20% Holdout Benchmark (N = 3,245)</h2>
  {_df_to_styled_html(ov_df)}

  <h2>2. TWDTW Sensor Ablation (k=7 k-NN, K=5 Medoids/Class)</h2>
  {_df_to_styled_html(tw_df)}

  <h2>3. Per-Crop Classification Report ({top_mc_name})</h2>
  {_df_to_styled_html(pc_top)}

  <h2>4. Mandya 100m Crop, Taluk &amp; Command Area Breakdown</h2>
  {_df_to_styled_html(area_df)}

  <h2>5. Holdout Diagnostics &amp; Feature Attribution (300 DPI)</h2>
  <div class="fig-grid">
    {f'<div class="fig-box"><img src="{fig_cm_b64}"><div class="fig-cap">24-Class &amp; Binary Holdout Confusion Matrix</div></div>' if fig_cm_b64 else ''}
    {f'<div class="fig-box"><img src="{fig_f1_b64}"><div class="fig-cap">Per-Crop Holdout F1 Comparison</div></div>' if fig_f1_b64 else ''}
  </div>
  {f'<div class="fig-box" style="margin-top:16px;"><img src="{fig_shap_b64}" style="max-height:460px;"><div class="fig-cap">Multi-Modal Feature Contribution (Prithvi vs. S2 vs. S1)</div></div>' if fig_shap_b64 else ''}
</div>
</body>
</html>"""
    out_html.write_text(html, encoding="utf-8")


def _add_styled_docx_table(doc: Any, df: pd.DataFrame, max_rows: int | None = None) -> None:
    from docx.oxml import OxmlElement, parse_xml
    from docx.oxml.ns import nsdecls, qn
    from docx.shared import Pt, RGBColor

    sub = df.head(max_rows) if max_rows else df
    table = doc.add_table(rows=1, cols=len(sub.columns))
    table.style = "Table Grid"
    hdr_cells = table.rows[0].cells
    for j, col in enumerate(sub.columns):
        hdr_cells[j].text = str(col)
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="065F46"/>')
        hdr_cells[j]._tc.get_or_add_tcPr().append(shading)
        for p in hdr_cells[j].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(8)
                r.font.color.rgb = RGBColor(255, 255, 255)

    for i, (_, row) in enumerate(sub.iterrows()):
        cells = table.add_row().cells
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, col in enumerate(sub.columns):
            val = row[col]
            cells[j].text = f"{val:.4f}" if isinstance(val, float) and pd.notna(val) else ("" if pd.isna(val) else str(val))
            shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg}"/>')
            cells[j]._tc.get_or_add_tcPr().append(shading)
            for p in cells[j].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(7.5)
        trPr = table.rows[-1]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))


def build_docx_report(
    ov_df: pd.DataFrame,
    pc_df: pd.DataFrame,
    tw_df: pd.DataFrame,
    area_df: pd.DataFrame,
    out_docx: Path,
) -> None:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.6)
        sec.bottom_margin = Inches(0.6)
        sec.left_margin = Inches(0.55)
        sec.right_margin = Inches(0.55)

    title = doc.add_heading("Mandya & Karnataka Crop Classification — Complete Analytical Report", level=0)
    for r in title.runs:
        r.font.color.rgb = RGBColor(6, 95, 70)

    p_meta = doc.add_paragraph(
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Locked 20% Holdout Ground Truth (N = 3,245) | "
        "Sentinel-1 SAR + Sentinel-2 Optical + Prithvi-EO-2.0-600M-TL + Ancillary Fusion"
    )
    p_meta.runs[0].font.size = Pt(9.5)

    bin_top = ov_df[ov_df["task"] == "binary"].sort_values("oa", ascending=False).iloc[0]
    mc_top = ov_df[ov_df["task"] == "multiclass"].sort_values("oa", ascending=False).iloc[0]
    doc.add_heading("1. Executive Summary", level=1)
    doc.add_paragraph(
        f"All 8 production pipelines were trained strictly on the 80% training split (12,983 polygons) and evaluated "
        f"on the untouched 20% holdout test split (3,245 polygons) across 24 crop classes. "
        f"Best Binary Sugarcane accuracy: {bin_top['model']} (OA = {bin_top['oa']:.4f}, Sugarcane F1 = {bin_top['sugarcane_f1']:.4f}, "
        f"ROC-AUC = {bin_top['roc_auc']:.4f}). Best 24-Class accuracy: {mc_top['model']} (OA = {mc_top['oa']:.4f}, "
        f"Macro-F1 = {mc_top['macro_f1']:.4f}, Kappa = {mc_top['kappa']:.4f})."
    )

    doc.add_heading("2. Complete All-Models Evaluation (Binary & 24-Class)", level=1)
    ov_cols = [c for c in ["model", "task", "oa", "macro_f1", "weighted_f1", "sugarcane_precision", "sugarcane_recall", "sugarcane_f1", "roc_auc", "pr_auc", "kappa"] if c in ov_df.columns]
    _add_styled_docx_table(doc, ov_df[ov_cols])

    doc.add_heading("3. TWDTW Sensor Ablation (S1 Only vs. S2 Only vs. S1+S2)", level=1)
    tw_cols = [c for c in ["model", "task", "oa", "sugarcane_precision", "sugarcane_recall", "sugarcane_f1", "macro_f1", "alpha", "beta", "n_prototypes", "knn_k"] if c in tw_df.columns]
    _add_styled_docx_table(doc, tw_df[tw_cols])

    doc.add_heading("4. Per-Crop Precision, Recall, F1 & Support (Top 2 Models)", level=1)
    pc_sub = pc_df[pc_df["model"].isin([bin_top["model"], mc_top["model"]])]
    _add_styled_docx_table(doc, pc_sub)

    doc.add_heading("5. Mandya 100m Crop Area Breakdown (ha & %)", level=1)
    _add_styled_docx_table(doc, area_df)

    fig_paths = [
        ("Holdout Confusion Matrix", FIGURES_DIR / "fig_test20_confusion.png"),
        ("Per-Crop Holdout F1 Comparison", FIGURES_DIR / "fig_test20_per_crop_f1.png"),
        ("Multi-Modal Feature Contribution (Prithvi vs. S2 vs. S1)", FIGURES_DIR / "fig4_shap_feature_importance.png"),
    ]
    avail_figs = [(cap, p) for cap, p in fig_paths if p.exists()]
    if avail_figs:
        doc.add_heading("6. Holdout Diagnostics & Feature Attribution (300 DPI)", level=1)
        for cap, fp in avail_figs:
            doc.add_paragraph(cap).runs[0].bold = True
            doc.add_picture(str(fp), width=Inches(6.8))

    # Dual-Season Sections (Kharif, Summer, Season Attribution, Combined 3-Category Area)
    kh_p = METRICS_DIR / "kharif_test20_metrics.csv"
    su_p = METRICS_DIR / "summer_test20_metrics.csv"
    sa_p = METRICS_DIR / "season_attribution_metrics.csv"
    ms_p = METRICS_DIR / "mandya_seasonal_area_stats.csv"
    if kh_p.exists() and su_p.exists():
        doc.add_heading("7. Dual-Season Evaluation: Kharif (Jul-Dec) Locked 20% Holdout", level=1)
        _add_styled_docx_table(doc, pd.read_csv(kh_p))
        doc.add_heading("8. Dual-Season Evaluation: Summer (Jan-May) Locked 20% Holdout", level=1)
        _add_styled_docx_table(doc, pd.read_csv(su_p))
    if sa_p.exists():
        doc.add_heading("9. Season Attribution Verification (Kharif vs. Summer)", level=1)
        _add_styled_docx_table(doc, pd.read_csv(sa_p))
    if ms_p.exists():
        doc.add_heading("10. Mandya Combined 3-Category & Seasonal Area Breakdown", level=1)
        _add_styled_docx_table(doc, pd.read_csv(ms_p))

    doc.save(out_docx)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ov_df = pd.read_csv(METRICS_DIR / "test_20pct_overall_metrics.csv")
    pc_df = pd.read_csv(METRICS_DIR / "test_20pct_per_crop_report.csv")
    tw_df = pd.read_csv(METRICS_DIR / "twdtw_sensor_comparison.csv")
    area_df = pd.read_csv(METRICS_DIR / "mandya_area_stats.csv")

    out_xlsx = REPORTS_DIR / "Mandya_All_Models_Metrics.xlsx"
    out_html = REPORTS_DIR / "Mandya_All_Models_Analytical_Report.html"
    out_docx = REPORTS_DIR / "Mandya_All_Models_Analytical_Report.docx"
    build_excel_report(ov_df, pc_df, tw_df, area_df, out_xlsx)
    build_html_report(ov_df, pc_df, tw_df, area_df, out_html)
    build_docx_report(ov_df, pc_df, tw_df, area_df, out_docx)
    print(f"Generated {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")
    print(f"Generated {out_xlsx} ({out_xlsx.stat().st_size / 1024:.1f} KB)")
    print(f"Generated {out_docx} ({out_docx.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
