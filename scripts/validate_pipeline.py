#!/usr/bin/env python3
"""
Static checks: leakage column scan, determinism, pipeline ordering contracts.
Run from repo root: python scripts/validate_pipeline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run import main as run_main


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
    keys = ("primary_model", "validation", "test")
    for k in keys:
        assert m1[k] == m2[k], f"Mismatch under {k}"
    # Float-heavy sections may differ slightly on some platforms; core selections must match
    assert m1["validation"]["tier_thresholds"] == m2["validation"]["tier_thresholds"]
    print("OK: two consecutive runs produced identical key metrics.")


def main():
    _assert_no_leakage_substrings()
    _assert_determinism()
    out = ROOT / "outputs" / "metrics.json"
    with open(out, encoding="utf-8") as f:
        m = json.load(f)
    assert m["leakage_checks"]["preprocessing_fit_on"] == "train_only"
    assert m["leakage_checks"]["smote_applied_to"] == "train_only_after_preprocessing"
    print("OK: metrics.json documents correct pipeline ordering.")
    print("All validation checks passed.")


if __name__ == "__main__":
    main()
