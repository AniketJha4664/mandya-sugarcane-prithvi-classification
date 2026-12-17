"""Shared Google Earth Engine initialization, data loading, and retry helpers."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

import ee
import geopandas as gpd
import pandas as pd
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MASTER_GT_PATH = PROCESSED_DIR / "master_gt.gpkg"

HIGH_VOLUME_ENDPOINT = "https://earthengine-highvolume.googleapis.com"
METRIC_CRS = "EPSG:32643"
KARNATAKA_BOUNDS = (74.0, 11.5, 78.0, 18.8)

T = TypeVar("T")


def _read_gee_config() -> tuple[str, Any | None]:
    """Read GEE_PROJECT_ID and optional service account credentials from env or st.secrets."""
    load_dotenv(PROJECT_ROOT / ".env")
    project_id = os.environ.get("GEE_PROJECT_ID", "").strip()
    sa_raw: Any | None = os.environ.get("GEE_SERVICE_ACCOUNT_JSON", "").strip() or None

    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is not None:
            if not project_id:
                if "GEE_PROJECT_ID" in secrets:
                    project_id = str(secrets["GEE_PROJECT_ID"]).strip()
                elif "gee" in secrets and "project_id" in secrets["gee"]:
                    project_id = str(secrets["gee"]["project_id"]).strip()
            if sa_raw is None:
                if "GEE_SERVICE_ACCOUNT_JSON" in secrets:
                    sa_raw = secrets["GEE_SERVICE_ACCOUNT_JSON"]
                elif "gee_service_account" in secrets:
                    sa_raw = dict(secrets["gee_service_account"])
    except Exception:
        pass

    return project_id, sa_raw


def has_gee_credentials() -> bool:
    """Return True if a GEE project ID is configured (plus service account JSON or local token)."""
    project_id, sa_raw = _read_gee_config()
    if not project_id:
        return False
    if sa_raw is not None:
        return True
    cred_file = Path.home() / ".config" / "earthengine" / "credentials"
    return cred_file.exists()


def init_gee() -> str:
    """Load GEE credentials from st.secrets or .env and initialize the High-Volume Endpoint."""
    project_id, sa_raw = _read_gee_config()
    if not project_id:
        raise RuntimeError(
            "GEE_PROJECT_ID is missing. Add it to .env locally or Streamlit Secrets (`GEE_PROJECT_ID` & `GEE_SERVICE_ACCOUNT_JSON`)."
        )
    if sa_raw is not None:
        sa_info = json.loads(sa_raw) if isinstance(sa_raw, str) else dict(sa_raw)
        sa_email = sa_info.get("client_email", "")
        if not sa_email:
            raise RuntimeError("GEE service account credentials missing 'client_email'.")
        credentials = ee.ServiceAccountCredentials(sa_email, key_data=json.dumps(sa_info))
        ee.Initialize(credentials=credentials, project=project_id, opt_url=HIGH_VOLUME_ENDPOINT)
    else:
        ee.Initialize(project=project_id, opt_url=HIGH_VOLUME_ENDPOINT)
    ee.data.setDeadline(120_000)
    session = ee.data._get_state().requests_session
    if session is not None:
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
        session.mount("https://", adapter)
    return project_id


def load_master_gt(dry_run: bool = False, n_dry_run: int = 20, seed: int = 42) -> gpd.GeoDataFrame:
    """Load master_gt.gpkg, optionally returning a deterministic stratified dry-run sample."""
    gdf = gpd.read_file(MASTER_GT_PATH, layer="ground_truth")
    if not dry_run:
        return gdf

    # Select 20 stratified polygons spanning districts and both sugarcane classes
    strata = gdf["district"].astype(str) + "__" + gdf["is_sugarcane"].astype(str)
    counts = strata.value_counts()

    # Allocate 1 sample per district-sugarcane stratum greedily by prevalence, then fill to 20
    selected_indices: list[int] = []
    rng = random.Random(seed)
    # Ensure at least 5 sugarcane and all 10 districts are represented
    sc_districts = (
        gdf[gdf["is_sugarcane"] == 1]["district"].value_counts().index.tolist()
    )
    for idx_d, dist in enumerate(sc_districts[:5]):
        pool = gdf[(gdf["district"] == dist) & (gdf["is_sugarcane"] == 1)].index.tolist()
        pool.sort()
        selected_indices.append(pool[rng.randrange(len(pool))])

    # Ensure every remaining district gets at least one non-sugarcane sample
    all_districts = sorted(gdf["district"].unique().tolist())
    for dist in all_districts:
        if len(selected_indices) >= n_dry_run:
            break
        already = any(gdf.loc[i, "district"] == dist for i in selected_indices)
        if not already:
            pool = gdf[(gdf["district"] == dist) & (gdf["is_sugarcane"] == 0)].index.tolist()
            if not pool:
                pool = gdf[gdf["district"] == dist].index.tolist()
            pool.sort()
            selected_indices.append(pool[rng.randrange(len(pool))])

    # Fill remaining slots up to n_dry_run proportionally across crop_label
    remaining_needed = n_dry_run - len(selected_indices)
    if remaining_needed > 0:
        remaining_df = gdf.drop(index=selected_indices).sort_values("sample_id")
        # Pick from underrepresented crop labels in remaining_df
        selected_crops = set(gdf.loc[selected_indices, "crop_label"].tolist())
        for crop in sorted(remaining_df["crop_label"].unique()):
            if remaining_needed == 0:
                break
            if crop not in selected_crops:
                pool = remaining_df[remaining_df["crop_label"] == crop].index.tolist()
                selected_indices.append(pool[rng.randrange(len(pool))])
                selected_crops.add(crop)
                remaining_needed -= 1

    if remaining_needed > 0:
        remaining_df = gdf.drop(index=selected_indices).sort_values("sample_id")
        step = max(1, len(remaining_df) // remaining_needed)
        extra = remaining_df.iloc[::step].index.tolist()[:remaining_needed]
        selected_indices.extend(extra)

    sub = gdf.loc[selected_indices[:n_dry_run]].sort_values("sample_id").reset_index(drop=True)
    return sub


def build_s2_cloud_masked_collection(
    start_date: str,
    end_date: str,
    roi: ee.Geometry,
    cs_threshold: float = 0.60,
    bands: list[str] | None = None,
) -> ee.ImageCollection:
    """Return S2_SR_HARMONIZED linked with Cloud Score+ and masked by cs_cdf >= threshold."""
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )
    cs = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )
    linked = s2.linkCollection(cs, ["cs_cdf"])

    def _mask(img: ee.Image) -> ee.Image:
        out = img.updateMask(img.select("cs_cdf").gte(cs_threshold))
        return out.select(bands) if bands is not None else out

    return linked.map(_mask)


def retry_with_backoff(
    fn: Callable[[], T],
    max_retries: int = 5,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    label: str = "operation",
) -> T:
    """Execute callable with exponential backoff and jitter on transient errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= max_retries:
                break
            delay = min(max_delay, base_delay * (2**attempt)) + random.uniform(0.0, 1.0)
            print(
                f"[Retry {attempt + 1}/{max_retries}] {label} failed ({exc}); "
                f"sleeping {delay:.1f}s...",
                flush=True,
            )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc
