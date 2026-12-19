import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_REPO = ROOT / "Mandya_Local_Dashboard.html"
OUT_DESKTOP = Path.home() / "Desktop" / "Mandya_GeoAI_Crop_Classification_v3.1_Final" / "Mandya_Local_Dashboard.html"

kharif_df = pd.read_csv(ROOT / "outputs" / "metrics" / "kharif_test20_metrics.csv")
summer_df = pd.read_csv(ROOT / "outputs" / "metrics" / "summer_test20_metrics.csv")
area_stats = json.load(open(ROOT / "outputs" / "v3_mandya_area_stats.json", "r", encoding="utf-8"))
pts_df = pd.read_parquet(ROOT / "outputs" / "maps" / "mandya_v3_points.parquet")

# Compact points: [lat, lon, field_type, kharif_crop, summer_crop, taluk]
pts_compact = [
    [
        round(float(r.lat), 4),
        round(float(r.lon), 4),
        str(r.field_type),
        str(r.kharif_crop),
        str(r.summer_crop),
        str(r.taluk),
    ]
    for r in pts_df.itertuples(index=False)
]

kharif_rows = kharif_df.to_dict(orient="records")
summer_rows = summer_df.to_dict(orient="records")

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Mandya Dual-Season 10m Geo-AI Dashboard (v3.1)</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
    :root {{
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #10b981;
      --blue: #38bdf8;
      --amber: #f59e0b;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 20px;
    }}
    .container {{ max-width: 1440px; margin: 0 auto; }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 20px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }}
    header h1 {{ font-size: 1.5rem; font-weight: 700; color: #fff; }}
    header .sub {{ font-size: 0.88rem; color: var(--muted); }}
    .badge {{
      background: rgba(16, 185, 129, 0.15);
      color: var(--accent);
      border: 1px solid rgba(16, 185, 129, 0.4);
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 600;
    }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 14px;
      margin-bottom: 22px;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
    }}
    .kpi .label {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .val {{ font-size: 1.55rem; font-weight: 700; margin: 6px 0 4px; color: #fff; }}
    .kpi .meta {{ font-size: 0.82rem; color: var(--blue); }}
    .section {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
      margin-bottom: 22px;
    }}
    .section h2 {{ font-size: 1.12rem; margin-bottom: 12px; color: #fff; }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      margin-bottom: 12px;
    }}
    .tab-btn {{
      background: #0f172a;
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 7px 14px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 0.85rem;
      font-weight: 600;
    }}
    .tab-btn.active {{
      background: var(--accent);
      color: #06281e;
      border-color: var(--accent);
    }}
    select {{
      background: #0f172a;
      color: var(--text);
      border: 1px solid var(--border);
      padding: 7px 12px;
      border-radius: 8px;
      font-size: 0.85rem;
    }}
    #map {{
      width: 100%;
      height: 540px;
      border-radius: 10px;
      border: 1px solid var(--border);
    }}
    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      margin-top: 10px;
      font-size: 0.8rem;
      color: var(--muted);
    }}
    .legend-item {{ display: flex; align-items: center; gap: 6px; }}
    .swatch {{ width: 12px; height: 12px; border-radius: 3px; display: inline-block; }}
    .charts-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 16px;
    }}
    .chart-box {{
      background: #0f172a;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      height: 330px;
    }}
    .chart-box h3 {{ font-size: 0.92rem; margin-bottom: 8px; color: var(--blue); }}
    .table-wrap {{ overflow-x: auto; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.83rem;
    }}
    th, td {{
      padding: 8px 10px;
      text-align: left;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }}
    th {{ color: var(--blue); font-weight: 600; background: #0f172a; }}
    tr:hover {{ background: rgba(56, 189, 248, 0.06); }}
    .pill {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
      background: rgba(56, 189, 248, 0.15);
      color: var(--blue);
    }}
  </style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>Mandya District — Dual-Season 10 m Geo-AI Crop Classification (v3.1)</h1>
      <div class="sub">Offline / Locally Hostable Dashboard &bull; Sentinel-1 + Sentinel-2 + Prithvi-EO-2.0-600M &bull; EPSG:32643</div>
    </div>
    <span class="badge">v3.1 Verified &bull; 9 Models</span>
  </header>

  <div class="kpis">
    <div class="kpi">
      <div class="label">Best Kharif Validation</div>
      <div class="val">OA 0.8885 &bull; &kappa; 0.7742</div>
      <div class="meta">Prithvi-EO-2.0-600M + XGBoost (Binary)</div>
    </div>
    <div class="kpi">
      <div class="label">Best Summer Validation</div>
      <div class="val">OA 0.8481 &bull; &kappa; 0.6965</div>
      <div class="meta">Prithvi-EO-2.0-600M + LightGBM (Binary)</div>
    </div>
    <div class="kpi">
      <div class="label">Best TWDTW Kappa</div>
      <div class="val">&kappa; 0.6510 / 0.4941</div>
      <div class="meta">0.6510 Kharif S1+S2 Bin &bull; 0.4941 Summer S2 MC</div>
    </div>
    <div class="kpi">
      <div class="label">Mandya 10 m Classified Area</div>
      <div class="val">291,871 ha</div>
      <div class="meta">EPSG:32643 &bull; 10.0 m &times; 10.0 m (0.01 ha/px)</div>
    </div>
  </div>

  <div class="section">
    <h2>Interactive Mandya 10 m Grid Map (Classified Agricultural Land Only)</h2>
    <div class="controls">
      <button class="tab-btn active" onclick="setLayer('kharif', this)">Kharif 2025 (Jul–Dec)</button>
      <button class="tab-btn" onclick="setLayer('summer', this)">Summer 2026 (Jan–May)</button>
      <button class="tab-btn" onclick="setLayer('combined', this)">Combined 3-Category</button>
      <select id="basemapSel" onchange="setBasemap(this.value)">
        <option value="osm" selected>OpenStreetMap (Blue Lakes)</option>
        <option value="esri">Esri Satellite Hybrid</option>
      </select>
      <select id="talukSel" onchange="renderMap()">
        <option value="ALL">All Taluks</option>
      </select>
      <select id="cropSel" onchange="renderMap()">
        <option value="ALL">All Crops / Field Types</option>
      </select>
    </div>
    <div id="map"></div>
    <div class="legend" id="mapLegend"></div>
  </div>

  <div class="section">
    <h2>Mandya 10 m Area Breakdown (ha &amp; %)</h2>
    <div class="charts-grid">
      <div class="chart-box">
        <h3>Kharif 2025 Top Crops (ha)</h3>
        <canvas id="chartKharif"></canvas>
      </div>
      <div class="chart-box">
        <h3>Summer 2026 Top Crops (ha)</h3>
        <canvas id="chartSummer"></canvas>
      </div>
      <div class="chart-box">
        <h3>Combined 3-Category Cropping Pattern (ha)</h3>
        <canvas id="chartCombined"></canvas>
      </div>
    </div>
  </div>

  <div class="section">
    <h2>Kharif (Jul–Dec) Validation Benchmark — All 9 Models</h2>
    <div class="table-wrap"><table id="tblKharif"></table></div>
  </div>

  <div class="section">
    <h2>Summer (Jan–May) Validation Benchmark — All 9 Models</h2>
    <div class="table-wrap"><table id="tblSummer"></table></div>
  </div>

  <div class="section">
    <h2>TWDTW Sensor Ablation (S1 Only vs S2 Only vs S1+S2) &amp; Season Attribution</h2>
    <p style="font-size:0.85rem;color:var(--muted);margin-bottom:10px;">
      Season Attribution Classifier (Kharif vs. Summer phenology): <span class="pill">OA 0.9991</span> <span class="pill">ROC-AUC 1.0000</span>
    </p>
    <div class="table-wrap"><table id="tblTwdtw"></table></div>
  </div>
</div>

<script>
const POINTS = {json.dumps(pts_compact, separators=(",", ":"))};
const KHARIF_METRICS = {json.dumps(kharif_rows, separators=(",", ":"))};
const SUMMER_METRICS = {json.dumps(summer_rows, separators=(",", ":"))};
const AREA_STATS = {json.dumps(area_stats, separators=(",", ":"))};

const COLORS = {{
  "Sugarcane": "#10b981",
  "Maize": "#f59e0b",
  "Ragi": "#f97316",
  "Paddy": "#06b6d4",
  "Coconut": "#22c55e",
  "Arecanut": "#14b8a6",
  "Fallow": "#64748b",
  "Cowpea": "#eab308",
  "Sunflower": "#facc15",
  "Groundnut": "#d97706",
  "Sorghum": "#a855f7",
  "Cotton": "#ec4899",
  "Bengalgram": "#8b5cf6",
  "Wheat": "#fbbf24",
  "Double Field (Both-Season Irrigated)": "#10b981",
  "Single Field": "#38bdf8",
  "Fallow Land": "#64748b"
}};
function getColor(label) {{
  if (COLORS[label]) return COLORS[label];
  let h = 0;
  for (let i = 0; i < label.length; i++) h = (h * 31 + label.charCodeAt(i)) % 360;
  return `hsl(${{h}}, 70%, 55%)`;
}}

let currentLayer = "kharif";
const map = L.map("map").setView([12.56, 76.88], 10);

const osmLayer = L.tileLayer("https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
  attribution: "&copy; OpenStreetMap contributors", maxZoom: 19
}});
const esriSat = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}", {{
  attribution: "Tiles &copy; Esri", maxZoom: 19
}});
const esriLabels = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{{z}}/{{y}}/{{x}}", {{
  maxZoom: 19
}});
const esriHybrid = L.layerGroup([esriSat, esriLabels]);

osmLayer.addTo(map);
const gridLayer = L.layerGroup().addTo(map);

function setBasemap(val) {{
  map.removeLayer(osmLayer);
  map.removeLayer(esriHybrid);
  if (val === "osm") osmLayer.addTo(map);
  else esriHybrid.addTo(map);
}}

// Populate Taluk dropdown
const taluks = [...new Set(POINTS.map(p => p[5]))].sort();
const talukSel = document.getElementById("talukSel");
taluks.forEach(t => {{
  const opt = document.createElement("option");
  opt.value = t; opt.textContent = t;
  talukSel.appendChild(opt);
}});

function populateCropDropdown() {{
  const cropSel = document.getElementById("cropSel");
  const idx = currentLayer === "kharif" ? 3 : (currentLayer === "summer" ? 4 : 2);
  const vals = [...new Set(POINTS.map(p => p[idx]))].sort();
  cropSel.innerHTML = '<option value="ALL">All Crops / Field Types</option>';
  vals.forEach(v => {{
    const opt = document.createElement("option");
    opt.value = v; opt.textContent = v;
    cropSel.appendChild(opt);
  }});
}}

function setLayer(layer, btn) {{
  currentLayer = layer;
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  populateCropDropdown();
  renderMap();
}}

function renderMap() {{
  gridLayer.clearLayers();
  const tFilter = document.getElementById("talukSel").value;
  const cFilter = document.getElementById("cropSel").value;
  const idx = currentLayer === "kharif" ? 3 : (currentLayer === "summer" ? 4 : 2);
  const d = 0.0022;
  const counts = {{}};

  for (let i = 0; i < POINTS.length; i++) {{
    const p = POINTS[i];
    if (tFilter !== "ALL" && p[5] !== tFilter) continue;
    const label = p[idx];
    if (cFilter !== "ALL" && label !== cFilter) continue;
    counts[label] = (counts[label] || 0) + 1;
    const col = getColor(label);
    const rect = L.rectangle([[p[0] - d, p[1] - d], [p[0] + d, p[1] + d]], {{
      color: col, weight: 0.4, fillColor: col, fillOpacity: 0.65
    }});
    rect.bindTooltip(
      `<b>Field Type:</b> ${{p[2]}}<br><b>Kharif Crop:</b> ${{p[3]}}<br><b>Summer Crop:</b> ${{p[4]}}<br><b>Taluk:</b> ${{p[5]}}`,
      {{ sticky: true }}
    );
    gridLayer.addLayer(rect);
  }}

  const leg = document.getElementById("mapLegend");
  leg.innerHTML = Object.entries(counts)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 12)
    .map(([k, v]) => `<div class="legend-item"><span class="swatch" style="background:${{getColor(k)}}"></span>${{k}} (${{v}})</div>`)
    .join("");
}}

populateCropDropdown();
renderMap();

function renderBarChart(canvasId, mapKey) {{
  const rows = AREA_STATS.filter(r => r.map === mapKey && r.class_name !== "Non-Agricultural / Masked")
    .sort((a, b) => b.area_ha - a.area_ha)
    .slice(0, 8);
  new Chart(document.getElementById(canvasId), {{
    type: "bar",
    data: {{
      labels: rows.map(r => r.class_name),
      datasets: [{{
        label: "Area (ha)",
        data: rows.map(r => r.area_ha),
        backgroundColor: rows.map(r => getColor(r.class_name)),
        borderRadius: 4
      }}]
    }},
    options: {{
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: {{ legend: {{ display: false }} }},
      scales: {{
        x: {{ ticks: {{ color: "#94a3b8" }}, grid: {{ color: "#1e293b" }} }},
        y: {{ ticks: {{ color: "#f8fafc", font: {{ size: 11 }} }}, grid: {{ display: false }} }}
      }}
    }}
  }});
}}
renderBarChart("chartKharif", "Kharif 2025");
renderBarChart("chartSummer", "Summer 2026");
renderBarChart("chartCombined", "Combined 3-Category");

function renderMetricsTable(tableId, rows) {{
  const cols = ["model", "task", "oa", "macro_f1", "weighted_f1", "sugarcane_f1", "roc_auc", "kappa"];
  const headers = ["Model", "Task", "OA", "Macro-F1", "Weighted-F1", "Sugarcane F1", "ROC-AUC", "Kappa"];
  let html = "<thead><tr>" + headers.map(h => `<th>${{h}}</th>`).join("") + "</tr></thead><tbody>";
  rows.forEach(r => {{
    html += "<tr>" + cols.map(c => {{
      const v = r[c];
      return `<td>${{typeof v === "number" ? v.toFixed(4) : v}}</td>`;
    }}).join("") + "</tr>";
  }});
  html += "</tbody>";
  document.getElementById(tableId).innerHTML = html;
}}
renderMetricsTable("tblKharif", KHARIF_METRICS);
renderMetricsTable("tblSummer", SUMMER_METRICS);

const twdtwRows = [
  ...KHARIF_METRICS.filter(r => r.model.includes("TWDTW")).map(r => ({{ season: "Kharif (Jul–Dec)", ...r }})),
  ...SUMMER_METRICS.filter(r => r.model.includes("TWDTW")).map(r => ({{ season: "Summer (Jan–May)", ...r }}))
];
(function renderTwdtw() {{
  const cols = ["season", "model", "task", "oa", "macro_f1", "weighted_f1", "sugarcane_f1", "roc_auc", "kappa"];
  const headers = ["Season", "Model", "Task", "OA", "Macro-F1", "Weighted-F1", "Sugarcane F1", "ROC-AUC", "Kappa"];
  let html = "<thead><tr>" + headers.map(h => `<th>${{h}}</th>`).join("") + "</tr></thead><tbody>";
  twdtwRows.forEach(r => {{
    html += "<tr>" + cols.map(c => {{
      const v = r[c];
      return `<td>${{typeof v === "number" ? v.toFixed(4) : v}}</td>`;
    }}).join("") + "</tr>";
  }});
  html += "</tbody>";
  document.getElementById("tblTwdtw").innerHTML = html;
}})();
</script>
</body>
</html>
"""

OUT_REPO.write_text(html, encoding="utf-8")
OUT_DESKTOP.parent.mkdir(parents=True, exist_ok=True)
OUT_DESKTOP.write_text(html, encoding="utf-8")
print(f"Wrote {OUT_REPO} ({OUT_REPO.stat().st_size / 1024:.1f} KB)")
print(f"Wrote {OUT_DESKTOP} ({OUT_DESKTOP.stat().st_size / 1024:.1f} KB)")
