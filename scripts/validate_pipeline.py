#!/usr/bin/env python3
"""
Validate the input schema, repeatability and exported decisions.
Run from repo root: python scripts/validate_pipeline.py
"""

from __future__ import annotations

import csv
import json
from collections import Counter
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run import load_config, main as run_main


def _assert_no_leakage_substrings():
    from pipeline.load_data import load_raw
    from pipeline.preprocess import forbidden_columns_present, prepare_xy_ids

    cfg_path = ROOT / "configs" / "default.yaml"
    raw_path = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
    if not raw_path.exists():
        print("SKIP: raw data missing (run run.py first to download).")
        return
    import yaml

    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    df = load_raw(raw_path)
    bad = forbidden_columns_present(df, cfg.get("forbidden_feature_substrings", []))
    assert not bad, bad
    X, y, _ = prepare_xy_ids(df)
    for col in X.columns:
        cl = col.lower()
        assert "churn score" not in cl
        assert "churn reason" not in cl
    print("OK: no forbidden / leakage columns in standard IBM CSV schema.")


def _assert_determinism():
    m1 = run_main()
    m2 = run_main()
    keys = ("primary_model", "validation", "test", "business_portfolio_summary_test")
    for k in keys:
        assert m1[k] == m2[k], f"Mismatch under {k}"
    print("OK: two consecutive runs produced identical key metrics.")


def _assert_exports(folder, metrics):
    thresholds = metrics["validation"]["tier_thresholds"]
    t1, t2 = thresholds["t1"], thresholds["t2"]
    assert thresholds["net_benefit_per_customer_vs_baseline_model"] >= 0
    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        predictions = list(csv.DictReader(stream))
    with (folder / "decisions.csv").open(encoding="utf-8", newline="") as stream:
        decisions = list(csv.DictReader(stream))
    impact = metrics["business_portfolio_summary_test"]
    assert len(predictions) == len(decisions) == impact["cohort_size"]
    assert len({row["customer_id"] for row in decisions}) == len(decisions)
    counts = Counter()
    for prediction, decision in zip(predictions, decisions):
        assert prediction["customer_id"] == decision["customer_id"]
        assert prediction["churn_proba"] == decision["churn_proba"]
        p = float(prediction["churn_proba"])
        for key, cutoff in (("threshold_t1", t1), ("threshold_t2", t2)):
            assert decision[key] == ("" if cutoff is None else str(cutoff))
        expected = "no_action"
        if t2 is not None and p >= t2:
            expected = "retention_program"
        elif t1 is not None and p >= t1:
            expected = "marketing_campaign"
        assert decision["recommended_action"] == expected
        counts[expected] += 1
    assert counts == Counter(impact["action_counts"])
    for key, cutoff, total in (
        ("classification_at_t2_high_tier", t2, counts["retention_program"]),
        ("classification_at_any_intervention", t1 if t1 is not None else t2,
         len(decisions) - counts["no_action"]),
    ):
        result = metrics["test"][key]
        if cutoff is None:
            assert result is None and total == 0
        else:
            matrix = result["confusion_matrix"]
            assert result["threshold"] == cutoff and matrix["tp"] + matrix["fp"] == total
    print("OK: every exported decision matches the model score and selected policy.")


def main():
    _assert_no_leakage_substrings()
    _assert_determinism()
    cfg = load_config()
    out = ROOT / cfg["paths"]["output_dir"] / "metrics.json"
    with open(out, encoding="utf-8") as f:
        m = json.load(f)
    assert m["leakage_checks"]["preprocessing_fit_on"] == "train_only"
    expected = "train_only_after_preprocessing" if cfg.get("smote", {}).get("enabled", True) else "disabled"
    assert m["leakage_checks"]["smote_applied_to"] == expected
    _assert_exports(out.parent, m)
    print("OK: metrics.json documents correct pipeline ordering.")
    print("All validation checks passed.")


if __name__ == "__main__":
    main()
