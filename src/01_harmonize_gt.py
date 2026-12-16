"""Harmonize raw ground-truth shapefiles into a single spatial CV-ready dataset.

Reads all raw ground-truth shapefiles under:
- data/raw/GT_Summer 2026/
- data/raw/FInal_GT/
- data/raw/Grount Truth/
- data/raw/Mandya_Hobli_sugracane.shp

Outputs:
- data/processed/master_gt.gpkg
- outputs/metrics/gt_summary.csv
"""

from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"

GT_SOURCES = [
    RAW_DIR / "GT_Summer 2026",
    RAW_DIR / "FInal_GT",
    RAW_DIR / "Grount Truth",
    RAW_DIR / "Mandya_Hobli_sugracane.shp",
]
DISTRICT_BOUNDARY_PATH = RAW_DIR / "District Boundary" / "District.shp"

METRIC_CRS = "EPSG:32643"  # WGS 84 / UTM zone 43N (Karnataka)
GEOGRAPHIC_CRS = "EPSG:4326"
DEDUP_RADIUS_M = 5.0
BLOCK_SIZE_M = 5000.0
MIN_CLASS_SAMPLES = 15
N_FOLDS = 5
RANDOM_STATE = 42

NULL_STRINGS = {"", "null", "none", "nan", "na"}

CROP_CANONICAL_MAP = {
    "sugarcane": "Sugarcane",
    "sugar cane": "Sugarcane",
    "rice": "Paddy",
    "paddy": "Paddy",
    "ragi": "Ragi",
    "maize": "Maize",
    "jowar": "Sorghum",
    "sorghum": "Sorghum",
    "moong": "Greengram",
    "greengram": "Greengram",
    "green gram": "Greengram",
    "cotton": "Cotton",
    "soyabean": "Soyabean",
    "soybean": "Soyabean",
    "urad": "Urad",
    "blackgram": "Urad",
    "tur": "Tur",
    "redgram": "Tur",
    "ginger": "Ginger",
    "tabacoo": "Tobacco",
    "tobacco": "Tobacco",
    "coconut": "Coconut",
    "arecanut": "Arecanut",
    "fallow": "Fallow",
    "groundnut": "Groundnut",
    "mixed": "Mixed",
    "others": "Others",
    "other": "Others",
    "mulberry": "Mulberry",
    "horsegram": "Horsegram",
    "banana": "Banana",
    "mangoes": "Mangoes",
    "mango": "Mangoes",
}

DISTRICT_NORMALIZE_MAP = {
    "davangere": "Davanagere",
    "davanagere": "Davanagere",
    "mysore": "Mysuru",
    "mysuru": "Mysuru",
    "belgaum": "Belagavi",
    "belagavi": "Belagavi",
    "gulbarga": "Kalaburagi",
    "kalaburagi": "Kalaburagi",
    "mandya": "Mandya",
    "haveri": "Haveri",
    "shivamogga": "Shivamogga",
    "yadgir": "Yadgir",
    "bidar": "Bidar",
    "dharwad": "Dharwad",
}

FILENAME_DISTRICT_PREFIXES = [
    ("davanagere", "Davanagere"),
    ("belagavi", "Belagavi"),
    ("bidar", "Bidar"),
    ("dharwad", "Dharwad"),
    ("haveri", "Haveri"),
    ("kalaburagi", "Kalaburagi"),
    ("mandya", "Mandya"),
    ("mysuru", "Mysuru"),
    ("shivamogga", "Shivamogga"),
    ("yadgir", "Yadgir"),
]

# Matches "Sugar cane ratun-P" or "<Crop> -<Stage>" / "<Crop>-<Stage>"
RATOON_PATTERN = re.compile(r"^sugar\s*cane\s+ratun-(.+)$", re.IGNORECASE)
STAGE_SUFFIX_PATTERN = re.compile(r"^(.*?)\s*-\s*([A-Za-z0-9]+)$")


def discover_gt_shapefiles() -> list[Path]:
    """Return sorted list of all raw ground-truth shapefile paths."""
    shapefiles: list[Path] = []
    for src in GT_SOURCES:
        if src.is_dir():
            shapefiles.extend(sorted(src.rglob("*.shp")))
        elif src.is_file() and src.suffix.lower() == ".shp":
            shapefiles.append(src)
        else:
            raise FileNotFoundError(f"Expected GT source not found: {src}")
    if not shapefiles:
        raise RuntimeError("No ground-truth shapefiles found.")
    return shapefiles


def clean_str(value: object) -> str:
    """Convert raw shapefile value to stripped string, treating null tokens as empty."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() in NULL_STRINGS else text


def parse_crop_and_stage(raw_name: str) -> tuple[str, str | None]:
    """Parse raw crop string into (canonical_crop, sub_stage)."""
    text = clean_str(raw_name)
    if not text:
        raise ValueError("Encountered empty crop label.")

    sub_stage: str | None = None
    base = text

    ratoon_match = RATOON_PATTERN.match(text)
    if ratoon_match:
        base = "Sugarcane"
        sub_stage = f"ratun-{ratoon_match.group(1).strip()}"
    else:
        suffix_match = STAGE_SUFFIX_PATTERN.match(text)
        if suffix_match:
            base = suffix_match.group(1).strip()
            sub_stage = suffix_match.group(2).strip()

    canonical = CROP_CANONICAL_MAP.get(base.lower())
    if canonical is None:
        raise KeyError(f"Unmapped crop label '{raw_name}' (base='{base}')")
    return canonical, sub_stage


def extract_unified_crop_columns(gdf: gpd.GeoDataFrame, rel_path: str) -> pd.DataFrame:
    """Coalesce Crop_Name, cropName, and Name (ignoring CCode) into canonical labels."""
    label_cols = [c for c in ("Crop_Name", "cropName", "Name") if c in gdf.columns]
    if not label_cols:
        raise ValueError(f"No recognized crop label columns in {rel_path}")

    raw_names: list[str] = []
    canon_labels: list[str] = []
    sub_stages: list[str | None] = []

    col_values = {col: [clean_str(v) for v in gdf[col].tolist()] for col in label_cols}

    for idx in range(len(gdf)):
        candidates = [(col, col_values[col][idx]) for col in label_cols if col_values[col][idx]]
        if not candidates:
            raise ValueError(f"Row {idx} in {rel_path} has no non-empty crop label.")

        parsed = [(col, raw, *parse_crop_and_stage(raw)) for col, raw in candidates]
        unique_canon = {p[2] for p in parsed}
        if len(unique_canon) > 1:
            raise ValueError(
                f"Conflicting crop labels at row {idx} in {rel_path}: {parsed}"
            )

        # Prefer Crop_Name -> cropName -> Name, and retain any non-null stage suffix
        _, primary_raw, primary_canon, primary_stage = parsed[0]
        if primary_stage is None:
            for _, _, _, stage in parsed[1:]:
                if stage is not None:
                    primary_stage = stage
                    break

        raw_names.append(primary_raw)
        canon_labels.append(primary_canon)
        sub_stages.append(primary_stage)

    return pd.DataFrame(
        {
            "raw_crop_name": raw_names,
            "crop_label": canon_labels,
            "sub_stage": sub_stages,
        },
        index=gdf.index,
    )


def infer_district(gdf: gpd.GeoDataFrame, shp_path: Path) -> pd.Series:
    """Extract and normalize district names from attributes with filename fallback."""
    stem_lower = shp_path.stem.lower()
    fallback = ""
    for prefix, canonical_dist in FILENAME_DISTRICT_PREFIXES:
        if prefix in stem_lower:
            fallback = canonical_dist
            break
    if not fallback:
        raise ValueError(f"Cannot infer fallback district from filename: {shp_path}")

    attr_cols = [c for c in ("districtNa", "kgisdistri", "District", "district") if c in gdf.columns]
    resolved: list[str] = []
    for idx in range(len(gdf)):
        raw_dist = ""
        for col in attr_cols:
            val = clean_str(gdf[col].iloc[idx])
            if val:
                raw_dist = val
                break
        if raw_dist:
            norm = DISTRICT_NORMALIZE_MAP.get(raw_dist.lower(), raw_dist.title())
        else:
            norm = fallback
        resolved.append(norm)

    return pd.Series(resolved, index=gdf.index, dtype="object")


def infer_season_and_folder(rel_path: str) -> tuple[str, str]:
    """Return (source_folder, season) from relative shapefile path."""
    if rel_path.startswith("GT_Summer 2026/"):
        return "GT_Summer 2026", "Summer_2026"
    if rel_path.startswith("FInal_GT/"):
        return "FInal_GT", "Kharif_2025"
    if rel_path.startswith("Grount Truth/Kharif_2025/"):
        return "Grount Truth", "Kharif_2025"
    if rel_path.startswith("Grount Truth/Summer/"):
        return "Grount Truth", "Summer_2025"
    if rel_path == "Mandya_Hobli_sugracane.shp":
        return "Mandya_Hobli_sugracane.shp", "Annual_Hobli"
    raise ValueError(f"Unexpected GT shapefile path: {rel_path}")


def parse_sowing_dates(gdf: gpd.GeoDataFrame) -> pd.Series:
    """Parse showingDat column (MM/DD/YYYY...) into ISO YYYY-MM-DD strings."""
    if "showingDat" not in gdf.columns:
        return pd.Series([None] * len(gdf), index=gdf.index, dtype="object")

    raw_vals = [clean_str(v) for v in gdf["showingDat"].tolist()]
    parsed = pd.to_datetime(
        [v if v else pd.NaT for v in raw_vals],
        format="mixed",
        dayfirst=False,
        errors="raise",
    )
    return pd.Series(
        [dt.strftime("%Y-%m-%d") if pd.notna(dt) else None for dt in parsed],
        index=gdf.index,
        dtype="object",
    )


def source_priority(rel_path: str) -> int:
    """Deterministic source priority for 5m deduplication (lower = kept first)."""
    if rel_path.startswith("GT_Summer 2026/"):
        return 0
    if rel_path == "Mandya_Hobli_sugracane.shp":
        return 1
    if rel_path.startswith("Grount Truth/Kharif_2025/"):
        return 2
    if rel_path.startswith("Grount Truth/Summer/"):
        return 3
    return 4


def load_all_shapefiles() -> gpd.GeoDataFrame:
    """Load, standardize, and concatenate all raw ground-truth shapefiles."""
    frames: list[gpd.GeoDataFrame] = []
    for shp_path in discover_gt_shapefiles():
        rel_path = shp_path.relative_to(RAW_DIR).as_posix()
        gdf = gpd.read_file(shp_path)
        if gdf.crs is None:
            raise ValueError(f"Missing CRS in {rel_path}")

        # Fix any invalid geometries and drop empty rows if any exist
        gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].copy()
        invalid_mask = ~gdf.geometry.is_valid
        if invalid_mask.any():
            gdf.loc[invalid_mask, "geometry"] = gdf.loc[invalid_mask, "geometry"].make_valid()

        crop_df = extract_unified_crop_columns(gdf, rel_path)
        source_folder, season = infer_season_and_folder(rel_path)
        districts = infer_district(gdf, shp_path)
        sowing_dates = parse_sowing_dates(gdf)
        crop_stage = (
            gdf["cropStageN"].map(lambda v: clean_str(v) or None)
            if "cropStageN" in gdf.columns
            else pd.Series([None] * len(gdf), index=gdf.index, dtype="object")
        )

        # Compute planar centroids in UTM 43N, then reproject to WGS84
        gdf_utm = gdf.to_crs(METRIC_CRS)
        centroids_utm = gdf_utm.geometry.centroid
        centroids_wgs84 = centroids_utm.to_crs(GEOGRAPHIC_CRS)
        geom_wgs84 = gdf.to_crs(GEOGRAPHIC_CRS).geometry

        standardized = gpd.GeoDataFrame(
            {
                "raw_crop_name": crop_df["raw_crop_name"].values,
                "crop_label": crop_df["crop_label"].values,
                "sub_stage": crop_df["sub_stage"].values,
                "crop_stage": crop_stage.values,
                "district": districts.values,
                "season": season,
                "source_folder": source_folder,
                "source_file": rel_path,
                "sowing_date": sowing_dates.values,
                "lat": centroids_wgs84.y.values,
                "lon": centroids_wgs84.x.values,
                "utm_x": centroids_utm.x.values,
                "utm_y": centroids_utm.y.values,
                "area_m2": gdf_utm.geometry.area.values,
                "source_priority": source_priority(rel_path),
                "orig_row_idx": np.arange(len(gdf), dtype=int),
            },
            geometry=geom_wgs84.values,
            crs=GEOGRAPHIC_CRS,
        )
        frames.append(standardized)

    combined = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=GEOGRAPHIC_CRS)
    return combined


def align_districts_with_boundary(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Align district labels with official Mandya/Mysuru boundary where available."""
    if not DISTRICT_BOUNDARY_PATH.exists():
        return gdf

    boundary = gpd.read_file(DISTRICT_BOUNDARY_PATH).to_crs(GEOGRAPHIC_CRS)
    centroid_pts = gpd.GeoDataFrame(
        {"_idx": gdf.index},
        geometry=gpd.points_from_xy(gdf["lon"], gdf["lat"]),
        crs=GEOGRAPHIC_CRS,
    )
    joined = gpd.sjoin(
        centroid_pts,
        boundary[["KGISDist_1", "geometry"]],
        how="left",
        predicate="within",
    )
    # Handle edge case if a point sits on boundary shared by 2 polygons
    joined = joined.drop_duplicates(subset=["_idx"]).set_index("_idx")
    matched = joined["KGISDist_1"].dropna()
    if not matched.empty:
        gdf = gdf.copy()
        gdf.loc[matched.index, "district"] = matched.values
    return gdf


def deduplicate_within_distance(
    gdf: gpd.GeoDataFrame, radius_m: float = DEDUP_RADIUS_M
) -> gpd.GeoDataFrame:
    """Deterministically deduplicate polygons whose centroids are within radius_m meters."""
    gdf = gdf.copy()
    gdf["_has_sowing"] = gdf["sowing_date"].notna()
    gdf = gdf.sort_values(
        by=["source_priority", "_has_sowing", "source_file", "orig_row_idx"],
        ascending=[True, False, True, True],
    ).reset_index(drop=True)

    coords = gdf[["utm_x", "utm_y"]].to_numpy()
    tree = cKDTree(coords)
    keep = np.ones(len(gdf), dtype=bool)
    for i in range(len(gdf)):
        if not keep[i]:
            continue
        for j in tree.query_ball_point(coords[i], r=radius_m):
            if j > i:
                keep[j] = False

    deduped = gdf.loc[keep].drop(columns=["_has_sowing", "source_priority", "orig_row_idx"])
    return deduped.reset_index(drop=True)


def group_rare_classes_and_target(
    gdf: gpd.GeoDataFrame, min_samples: int = MIN_CLASS_SAMPLES
) -> gpd.GeoDataFrame:
    """Group classes with fewer than min_samples into 'Others' and create binary target."""
    gdf = gdf.copy()
    counts = gdf["crop_label"].value_counts()
    rare_classes = sorted(counts[counts < min_samples].index.tolist())
    if rare_classes:
        print(f"Grouping rare classes (<{min_samples} samples) into 'Others': {rare_classes}")
        gdf.loc[gdf["crop_label"].isin(rare_classes), "crop_label"] = "Others"

    gdf["is_sugarcane"] = (gdf["crop_label"] == "Sugarcane").astype(int)
    return gdf


def assign_spatial_cv_folds(
    gdf: gpd.GeoDataFrame,
    block_size_m: float = BLOCK_SIZE_M,
    n_splits: int = N_FOLDS,
    random_state: int = RANDOM_STATE,
) -> gpd.GeoDataFrame:
    """Assign 5-fold StratifiedGroupKFold splits grouped by 5 km UTM spatial blocks."""
    gdf = gdf.copy()
    bx = np.floor(gdf["utm_x"].to_numpy() / block_size_m).astype(int)
    by = np.floor(gdf["utm_y"].to_numpy() / block_size_m).astype(int)
    gdf["spatial_block"] = [f"{x}_{y}" for x, y in zip(bx, by)]

    sgkf = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    fold_ids = np.full(len(gdf), -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(gdf, y=gdf["crop_label"], groups=gdf["spatial_block"])
    ):
        fold_ids[val_idx] = fold_idx

    if (fold_ids < 0).any():
        raise RuntimeError("Failed to assign fold_id to all samples.")
    gdf["fold_id"] = fold_ids
    return gdf


def verify_outputs(gdf: gpd.GeoDataFrame) -> None:
    """Run integrity assertions on deduplication, spatial blocking, and targets."""
    coords = gdf[["utm_x", "utm_y"]].to_numpy()
    remaining_pairs = cKDTree(coords).query_pairs(r=DEDUP_RADIUS_M)
    assert len(remaining_pairs) == 0, f"Found {len(remaining_pairs)} pairs within 5m!"

    block_folds = gdf.groupby("spatial_block")["fold_id"].nunique()
    leaked_blocks = block_folds[block_folds > 1]
    assert leaked_blocks.empty, f"Spatial block leakage across folds: {leaked_blocks}"

    counts = gdf["crop_label"].value_counts()
    small = counts[counts < MIN_CLASS_SAMPLES]
    assert small.empty, f"Found crop_label with <{MIN_CLASS_SAMPLES} samples: {small.to_dict()}"

    assert set(gdf["fold_id"].unique()) == set(range(N_FOLDS))
    assert set(gdf["is_sugarcane"].unique()) <= {0, 1}
    assert gdf.crs.to_epsg() == 4326


def build_summary_table(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Build tidy summary dataframe covering crops, districts, sources, binary, and folds."""
    total_n = len(gdf)
    sections: list[tuple[str, pd.Series]] = [
        ("overall", pd.Series(["All Samples"] * total_n, index=gdf.index)),
        ("crop_label", gdf["crop_label"]),
        ("district", gdf["district"]),
        ("source_folder", gdf["source_folder"]),
        (
            "binary_balance",
            gdf["is_sugarcane"].map({1: "Sugarcane (1)", 0: "Non-Sugarcane (0)"}),
        ),
        ("fold_id", gdf["fold_id"].map(lambda f: f"Fold {f}")),
    ]

    rows: list[dict[str, object]] = []
    for summary_type, group_series in sections:
        grouped = (
            gdf.assign(_cat=group_series)
            .groupby("_cat", sort=False)
            .agg(
                total_count=("is_sugarcane", "size"),
                sugarcane_count=("is_sugarcane", "sum"),
            )
            .reset_index()
        )
        if summary_type in {"crop_label", "district", "source_folder", "binary_balance"}:
            grouped = grouped.sort_values(
                by=["total_count", "_cat"], ascending=[False, True]
            )
        else:
            grouped = grouped.sort_values(by="_cat", ascending=True)

        for _, rec in grouped.iterrows():
            cnt = int(rec["total_count"])
            sc_cnt = int(rec["sugarcane_count"])
            non_sc = cnt - sc_cnt
            rows.append(
                {
                    "summary_type": summary_type,
                    "category": rec["_cat"],
                    "total_count": cnt,
                    "sugarcane_count": sc_cnt,
                    "non_sugarcane_count": non_sc,
                    "sugarcane_pct": round(100.0 * sc_cnt / cnt, 2) if cnt else 0.0,
                    "share_pct": round(100.0 * cnt / total_n, 2) if total_n else 0.0,
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    raw_gdf = load_all_shapefiles()
    print(f"Loaded raw polygons: {len(raw_gdf)}")

    raw_gdf = align_districts_with_boundary(raw_gdf)
    dedup_gdf = deduplicate_within_distance(raw_gdf, radius_m=DEDUP_RADIUS_M)
    print(f"After <= {DEDUP_RADIUS_M:.0f}m deduplication: {len(dedup_gdf)} (removed {len(raw_gdf) - len(dedup_gdf)})")

    harmonized_gdf = group_rare_classes_and_target(dedup_gdf, min_samples=MIN_CLASS_SAMPLES)
    harmonized_gdf = assign_spatial_cv_folds(harmonized_gdf)
    harmonized_gdf.insert(0, "sample_id", np.arange(1, len(harmonized_gdf) + 1, dtype=int))

    # Drop temporary UTM helper columns before final export
    export_cols = [
        "sample_id",
        "crop_label",
        "is_sugarcane",
        "sub_stage",
        "crop_stage",
        "raw_crop_name",
        "district",
        "season",
        "source_folder",
        "source_file",
        "sowing_date",
        "lat",
        "lon",
        "area_m2",
        "spatial_block",
        "fold_id",
        "geometry",
    ]
    verify_outputs(harmonized_gdf)
    out_gdf = harmonized_gdf[export_cols].copy()

    gpkg_path = PROCESSED_DIR / "master_gt.gpkg"
    out_gdf.to_file(gpkg_path, layer="ground_truth", driver="GPKG")
    print(f"Saved GeoPackage: {gpkg_path} ({len(out_gdf)} rows, CRS={out_gdf.crs.to_string()})")

    summary_df = build_summary_table(out_gdf)
    summary_path = METRICS_DIR / "gt_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary CSV: {summary_path}\n")

    for stype in ["overall", "crop_label", "district", "source_folder", "binary_balance", "fold_id"]:
        sub = summary_df[summary_df["summary_type"] == stype]
        print(f"=== {stype.upper()} ===")
        print(sub.drop(columns=["summary_type"]).to_string(index=False))
        print()

    mandya_df = out_gdf[out_gdf["district"] == "Mandya"]
    print("=== MANDYA SUBSET CHECK ===")
    print(f"Mandya total: {len(mandya_df)}, Sugarcane: {int(mandya_df['is_sugarcane'].sum())}, Non-Sugarcane: {int((1 - mandya_df['is_sugarcane']).sum())}")
    print(mandya_df.groupby(["crop_label", "source_folder"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
