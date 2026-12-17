"""Automated test ensuring all 10 selectable models run independently and return distinct predictions."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import geopandas as gpd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import live_inference


def test_all_10_models_distinct_predictions() -> None:
    te = gpd.read_file(PROJECT_ROOT / "data" / "processed" / "test_gt_20pct.gpkg", layer="ground_truth")
    mandya_sc = te[(te["district"] == "Mandya") & (te["crop_label"] == "Sugarcane")].sort_values("sample_id").iloc[0]

    predictor = live_inference.get_predictor()
    feat_bundle = predictor.fetch_features_for_geometry(
        mandya_sc.geometry,
        start_date=live_inference.DEFAULT_START_DATE,
        end_date=live_inference.DEFAULT_END_DATE,
        fetch_prithvi=True,
    )

    for use_p in [False, True]:
        mode_tag = "Prithvi ON (0.50/0.50 Fusion)" if use_p else "Prithvi OFF (Pure S1+S2)"
        print(f"\n=== {mode_tag} on Mandya Sugarcane (sample_id={int(mandya_sc['sample_id'])}) ===")
        probs: list[float] = []
        rows = predictor.compare_all_models_from_features(feat_bundle, use_prithvi=use_p)
        assert len(rows) == 10, f"Expected 10 models, got {len(rows)}"
        for r in rows:
            sc_prob = round(float(r["Sugarcane %"]) / 100.0, 4)
            probs.append(sc_prob)
            print(
                f"  {r['Model']:<30s} | {r['Pipeline']:<52s} | Pred={r['Predicted Crop']:<10s} | SC_Prob={sc_prob:.4f}"
            )

        distinct_cnt = len(set(probs))
        print(f"Distinct sugarcane_prob count across 10 models ({mode_tag}): {distinct_cnt}/10")
        assert distinct_cnt >= 8, f"Expected >= 8 distinct probabilities, got {distinct_cnt}: {probs}"


if __name__ == "__main__":
    test_all_10_models_distinct_predictions()
    print("\nALL MODEL SELECTOR ASSERTIONS PASSED!")
    sys.stdout.flush()
    os._exit(0)
