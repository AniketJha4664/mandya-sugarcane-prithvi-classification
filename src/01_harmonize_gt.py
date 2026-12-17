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
    RAW_DIR / "Final_Comepting _Sugarcane Crop",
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
    "bajra": "Bajra",
    "bengalgram": "Bengalgram",
    "gram": "Bengalgram",
    "red chillies (mirchie)": "Chilli",
    "chilli": "Chilli",
    "sunflower": "Sunflower",
    "wheat": "Wheat",
    "cowpea": "Cowpea",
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
    "bagalkot": "Bagalkote",
    "bagalkote": "Bagalkote",
}

FILENAME_DISTRICT_PREFIXES = [
    ("davanagere", "Davanagere"),
    ("bagalkote", "Bagalkote"),
    ("bagalkot", "Bagalkote"),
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
    """Coalesce Crop_Name1, Crop_Name, Crop_name, CropName, cropName, and Name (ignoring CCode)."""
    label_cols = [
        c
        for c in ("Crop_Name1", "Crop_Name", "Crop_name", "CropName", "cropName", "Name")
        if c in gdf.columns
    ]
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

    attr_cols = [
        c
        for c in ("District_N", "districtNa", "kgisdistri", "District", "district")
        if c in gdf.columns
    ]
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
    if rel_path.startswith("Final_Comepting _Sugarcane Crop/"):
        rel_lower = rel_path.lower()
        if "kharif" in rel_lower:
            return "Final_Comepting _Sugarcane Crop", "Kharif_2025"
        if "rabi" in rel_lower:
            return "Final_Comepting _Sugarcane Crop", "Rabi_2025"
        if "summer" in rel_lower:
            return "Final_Comepting _Sugarcane Crop", "Summer_2025"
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
    if rel_path.startswith("Final_Comepting _Sugarcane Crop/"):
        return 5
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
        norm_matched = [
            DISTRICT_NORMALIZE_MAP.get(clean_str(v).lower(), clean_str(v))
            for v in matched.values
        ]
        gdf.loc[matched.index, "district"] = norm_matched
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


def preserve_v1_sample_ids(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Preserve sample_id values from master_gt.gpkg for matched polygons and assign sequential IDs to new ones."""
    gdf = gdf.copy()
    v1_path = PROCESSED_DIR / "master_gt.gpkg"
    if not v1_path.exists():
        gdf.insert(0, "sample_id", np.arange(1, len(gdf) + 1, dtype=int))
        return gdf

    v1 = gpd.read_file(v1_path, layer="ground_truth")
    v1_utm = v1.to_crs(METRIC_CRS).geometry.centroid
    v1_coords = np.column_stack([v1_utm.x.to_numpy(), v1_utm.y.to_numpy()])
    v1_ids = v1["sample_id"].to_numpy(dtype=int)

    cur_coords = gdf[["utm_x", "utm_y"]].to_numpy()
    dists, nearest_idx = cKDTree(v1_coords).query(cur_coords, k=1)

    assigned = np.full(len(gdf), -1, dtype=int)
    used_v1_ids: set[int] = set()
    # Match exact / <1m first, then <= DEDUP_RADIUS_M ties in ascending distance
    candidate_order = np.argsort(dists)
    for row_i in candidate_order:
        if dists[row_i] <= 1.0:
            v1_id = int(v1_ids[nearest_idx[row_i]])
            if v1_id not in used_v1_ids:
                assigned[row_i] = v1_id
                used_v1_ids.add(v1_id)

    missing_v1 = set(int(x) for x in v1_ids) - used_v1_ids
    if missing_v1:
        raise RuntimeError(
            f"Failed to preserve {len(missing_v1)} v1 sample_ids (e.g. {sorted(missing_v1)[:5]})."
        )

    next_id = int(v1_ids.max()) + 1
    new_mask = assigned < 0
    new_indices = np.where(new_mask)[0]
    assigned[new_indices] = np.arange(next_id, next_id + len(new_indices), dtype=int)

    gdf.insert(0, "sample_id", assigned)
    gdf = gdf.sort_values("sample_id").reset_index(drop=True)
    print(f"Preserved {len(used_v1_ids)} v1 sample_ids; assigned {len(new_indices)} new IDs ({next_id}..{next_id + max(len(new_indices) - 1, 0)}).")
    return gdf


def assign_spatial_cv_folds(
    gdf: gpd.GeoDataFrame,
    block_size_m: float = BLOCK_SIZE_M,
    n_splits: int = N_FOLDS,
    random_state: int = RANDOM_STATE,
) -> gpd.GeoDataFrame:
    """Create strict 80% Train / 20% Locked Holdout split and 5-fold StratifiedGroupKFold inside train_80pct."""
    gdf = gdf.copy()
    bx = np.floor(gdf["utm_x"].to_numpy() / block_size_m).astype(int)
    by = np.floor(gdf["utm_y"].to_numpy() / block_size_m).astype(int)
    gdf["spatial_block"] = [f"{x}_{y}" for x, y in zip(bx, by)]

    sgkf_split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    best_score = float("inf")
    best_test_mask = None
    crops = gdf["crop_label"].to_numpy()
    class_counts = gdf["crop_label"].value_counts()

    for _, candidate_test_idx in sgkf_split.split(gdf, y=crops, groups=gdf["spatial_block"]):
        cand_mask = np.zeros(len(gdf), dtype=bool)
        cand_mask[candidate_test_idx] = True
        score = 0.0
        for cls_name, tot_n in class_counts.items():
            test_n = int((crops[cand_mask] == cls_name).sum())
            train_n = int(tot_n - test_n)
            target_test = max(1.0, 0.2 * tot_n)
            score += abs(test_n - target_test) / target_test
            if test_n == 0 or train_n < 5:
                score += 1000.0
        if score < best_score:
            best_score = score
            best_test_mask = cand_mask

    assert best_test_mask is not None
    is_test = best_test_mask.copy()

    # Check if any crop class still has <15% test share or 0 test samples; fix greedily by block if >=2 blocks, else within-class stratified
    rng = np.random.default_rng(random_state)
    for cls_name, tot_n in class_counts.items():
        cls_mask = crops == cls_name
        test_n = int((cls_mask & is_test).sum())
        target_n = max(1, int(round(0.2 * tot_n)))
        if test_n == 0:
            cls_blocks = pd.Series(gdf.loc[cls_mask, "spatial_block"]).unique().tolist()
            if len(cls_blocks) >= 2:
                # Pick block whose count is closest to target_n without emptying other crops in train
                best_blk = None
                best_diff = float("inf")
                for blk in cls_blocks:
                    blk_mask = gdf["spatial_block"].to_numpy() == blk
                    blk_cls_n = int((blk_mask & cls_mask).sum())
                    # Verify no other class loses all train samples if this block moves to test
                    safe = True
                    for other_cls in np.unique(crops[blk_mask]):
                        rem_train = int(((crops == other_cls) & (~is_test) & (~blk_mask)).sum())
                        if rem_train < 4:
                            safe = False
                            break
                    if safe and abs(blk_cls_n - target_n) < best_diff:
                        best_diff = abs(blk_cls_n - target_n)
                        best_blk = blk
                if best_blk is not None:
                    is_test[gdf["spatial_block"].to_numpy() == best_blk] = True
                    continue
            # Fallback only when single spatial block prevents block-level 80/20
            cls_indices = np.where(cls_mask)[0]
            chosen = rng.choice(cls_indices, size=target_n, replace=False)
            is_test[chosen] = True

    gdf["split"] = np.where(is_test, "test_20pct", "train_80pct")

    # Assign 5-fold StratifiedGroupKFold inside train_80pct (test_20pct receives fold_id = -1)
    fold_ids = np.full(len(gdf), -1, dtype=int)
    train_mask = ~is_test
    train_df = gdf.loc[train_mask]
    sgkf_cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_indices = np.where(train_mask)[0]
    for fold_idx, (_, val_rel_idx) in enumerate(
        sgkf_cv.split(train_df, y=train_df["crop_label"], groups=train_df["spatial_block"])
    ):
        fold_ids[train_indices[val_rel_idx]] = fold_idx

    if (fold_ids[train_mask] < 0).any():
        raise RuntimeError("Failed to assign fold_id to all train_80pct samples.")
    gdf["fold_id"] = fold_ids
    return gdf


def verify_outputs(gdf: gpd.GeoDataFrame) -> None:
    """Run integrity assertions on deduplication, 80/20 split, spatial blocking, and targets."""
    coords = gdf[["utm_x", "utm_y"]].to_numpy()
    remaining_pairs = cKDTree(coords).query_pairs(r=DEDUP_RADIUS_M)
    assert len(remaining_pairs) == 0, f"Found {len(remaining_pairs)} pairs within 5m!"

    train_gdf = gdf[gdf["split"] == "train_80pct"]
    test_gdf = gdf[gdf["split"] == "test_20pct"]
    assert len(train_gdf) + len(test_gdf) == len(gdf)

    # Spatial block leakage check across train folds
    block_folds = train_gdf.groupby("spatial_block")["fold_id"].nunique()
    leaked_blocks = block_folds[block_folds > 1]
    assert leaked_blocks.empty, f"Spatial block leakage across train folds: {leaked_blocks}"

    # Verify every crop class appears in BOTH train_80pct and test_20pct
    all_crops = set(gdf["crop_label"].unique())
    assert set(train_gdf["crop_label"].unique()) == all_crops, "Missing crop in train_80pct!"
    assert set(test_gdf["crop_label"].unique()) == all_crops, "Missing crop in test_20pct!"

    counts = gdf["crop_label"].value_counts()
    small = counts[counts < MIN_CLASS_SAMPLES]
    assert small.empty, f"Found crop_label with <{MIN_CLASS_SAMPLES} samples: {small.to_dict()}"

    assert set(train_gdf["fold_id"].unique()) == set(range(N_FOLDS))
    assert set(test_gdf["fold_id"].unique()) == {-1}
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
        ("split", gdf["split"]),
        ("fold_id", gdf["fold_id"].map(lambda f: "Test_20pct (-1)" if f == -1 else f"Fold {f}")),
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


def build_v2_split_summary(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Build exact per-crop 80% Train vs. 20% Locked Holdout split summary table."""
    rows: list[dict[str, object]] = []
    crop_order = gdf["crop_label"].value_counts().index.tolist()
    for crop in crop_order:
        sub = gdf[gdf["crop_label"] == crop]
        tot = len(sub)
        tr = int((sub["split"] == "train_80pct").sum())
        te = int((sub["split"] == "test_20pct").sum())
        row = {
            "crop_label": crop,
            "total_count": tot,
            "train_80pct": tr,
            "test_20pct": te,
            "train_pct": round(100.0 * tr / tot, 2) if tot else 0.0,
            "test_pct": round(100.0 * te / tot, 2) if tot else 0.0,
        }
        for fid in range(N_FOLDS):
            row[f"fold_{fid}"] = int((sub["fold_id"] == fid).sum())
        rows.append(row)

    tot_all = len(gdf)
    tr_all = int((gdf["split"] == "train_80pct").sum())
    te_all = int((gdf["split"] == "test_20pct").sum())
    total_row: dict[str, object] = {
        "crop_label": "TOTAL",
        "total_count": tot_all,
        "train_80pct": tr_all,
        "test_20pct": te_all,
        "train_pct": round(100.0 * tr_all / tot_all, 2) if tot_all else 0.0,
        "test_pct": round(100.0 * te_all / tot_all, 2) if tot_all else 0.0,
    }
    for fid in range(N_FOLDS):
        total_row[f"fold_{fid}"] = int((gdf["fold_id"] == fid).sum())
    rows.append(total_row)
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
    harmonized_gdf = preserve_v1_sample_ids(harmonized_gdf)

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
        "split",
        "fold_id",
        "geometry",
    ]
    verify_outputs(harmonized_gdf)
    out_gdf = harmonized_gdf[export_cols].copy()

    gpkg_path = PROCESSED_DIR / "master_gt_v2.gpkg"
    out_gdf.to_file(gpkg_path, layer="ground_truth", driver="GPKG")
    print(f"Saved GeoPackage: {gpkg_path} ({len(out_gdf)} rows, CRS={out_gdf.crs.to_string()})")

    train_path = PROCESSED_DIR / "train_gt_80pct.gpkg"
    test_path = PROCESSED_DIR / "test_gt_20pct.gpkg"
    out_gdf[out_gdf["split"] == "train_80pct"].to_file(train_path, layer="ground_truth", driver="GPKG")
    out_gdf[out_gdf["split"] == "test_20pct"].to_file(test_path, layer="ground_truth", driver="GPKG")
    print(f"Saved 80/20 splits: {train_path} ({(out_gdf['split']=='train_80pct').sum()}), {test_path} ({(out_gdf['split']=='test_20pct').sum()})")

    split_summary_df = build_v2_split_summary(out_gdf)
    split_summary_path = METRICS_DIR / "gt_v2_split_summary.csv"
    split_summary_df.to_csv(split_summary_path, index=False)
    print(f"Saved 80/20 split summary CSV: {split_summary_path}")

    summary_df = build_summary_table(out_gdf)
    summary_path = METRICS_DIR / "gt_summary_v2.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary CSV: {summary_path}\n")

    print("=== GT V2 80% TRAIN / 20% LOCKED HOLDOUT SPLIT SUMMARY ===")
    print(split_summary_df.to_string(index=False))
    print()

    for stype in ["district", "source_folder", "binary_balance"]:
        sub = summary_df[summary_df["summary_type"] == stype]
        print(f"=== {stype.upper()} ===")
        print(sub.drop(columns=["summary_type"]).to_string(index=False))
        print()

    train_blocks = set(out_gdf.loc[out_gdf["split"] == "train_80pct", "spatial_block"])
    test_blocks = set(out_gdf.loc[out_gdf["split"] == "test_20pct", "spatial_block"])
    overlap_blocks = train_blocks & test_blocks
    print(f"Spatial block overlap between train_80pct and test_20pct: {len(overlap_blocks)} blocks")


if __name__ == "__main__":
    main()
