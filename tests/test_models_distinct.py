"""Verify all 8 selectable model options in MODEL_REGISTRY run cleanly and return strictly distinct probabilities."""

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


def test_models_strictly_distinct() -> None:
    te = gpd.read_file(PROJECT_ROOT / "data" / "processed" / "test_gt_20pct.gpkg", layer="ground_truth")
    mandya_sc = te[(te["district"] == "Mandya") & (te["crop_label"] == "Sugarcane")].sort_values("sample_id").iloc[0]

    predictor = live_inference.get_predictor()

    # 1. Verify zero silent fallback (unknown model must raise KeyError)
    try:
        predictor.predict_with_model({"X_ts": None, "X_seq": None, "ts_payload": {}, "location": {}, "date_range": {}}, "UNKNOWN_MODEL")
        raise AssertionError("Expected KeyError for unknown model name!")
    except KeyError:
        print("Strict KeyError check passed: unknown model rejected with KeyError.")

    # 2. Extract real live S1 + S2 + Prithvi features ONCE for the Mandya test field
    feat_bundle = predictor.fetch_features_for_geometry(
        mandya_sc.geometry,
        start_date=live_inference.DEFAULT_START_DATE,
        end_date=live_inference.DEFAULT_END_DATE,
        fetch_prithvi=True,
    )

    # 3. Evaluate ALL 8 options strictly via MODEL_REGISTRY
    print(f"\n=== 8-Option Strict Registry Check on Mandya Sugarcane (sample_id={int(mandya_sc['sample_id'])}) ===")
    sc_probs: list[float] = []
    prob_vectors: list[tuple[float, ...]] = []

    for model_name in live_inference.SUPPORTED_MODELS:
        res = predictor.predict_with_model(feat_bundle, model_name=model_name)
        sc_p = float(res["sugarcane_prob"])
        sc_probs.append(sc_p)
        p_vec = tuple(res["all_class_probabilities"][c] for c in predictor.classes[:5])
        prob_vectors.append((sc_p,) + p_vec)
        t3 = ", ".join(f"{x['crop']} ({x['probability']*100:.1f}%)" for x in res["top3_crops"])
        print(f"  {model_name:<42s} | Pred={res['predicted_crop']:<10s} | SC={sc_p:.4f} | Top3=[{t3}]")

    n_distinct_sc = len(set(sc_probs))
    n_distinct_vec = len(set(prob_vectors))
    print(f"\nDistinct sugarcane_prob count: {n_distinct_sc}/8 | Distinct probability vectors: {n_distinct_vec}/8")
    assert n_distinct_sc == 8, f"Expected all 8 models to have distinct sugarcane_prob, got {sc_probs}"
    assert n_distinct_vec == 8, "Expected all 8 models to produce distinct multi-class probability distributions!"


if __name__ == "__main__":
    test_models_strictly_distinct()
    print("\nALL 8 MODEL DISTINCTNESS ASSERTIONS PASSED!")
    sys.stdout.flush()
    os._exit(0)
