#!/usr/bin/env python3
"""
Customer Retention Decision System — one-command end-to-end run.

Raw → split → preprocess (train-fit) → SMOTE (train only) → model →
validation tuning → test evaluation → CSV/JSON outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from imblearn.over_sampling import SMOTE
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decision_engine.business import summarize_portfolio_impact
from decision_engine.rules import assign_tiers
from evaluation.metrics import (
    classification_metrics_at_threshold,
    compute_calibration_bins,
    roc_pr_scalar_summary,
)
from evaluation.thresholds import (
    best_fbeta_threshold,
    grid_search_tier_thresholds,
)
from models.train import positive_class_proba, train_logistic_regression, train_random_forest
from pipeline.csv_export import write_report
from pipeline.limits import limit_ingest
from pipeline.load_data import ensure_raw_data
from pipeline.preprocess import (
    build_preprocessor,
    fit_transform_train,
    forbidden_columns_present,
    prepare_xy_ids,
    transform,
)
from pipeline.split import stratified_train_val_test_split


def load_config(path: Path | None = None) -> dict:
    cfg_path = path or ROOT / "configs" / "default.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(config_path: Path | None = None) -> dict:
    cfg = load_config(config_path)
    seed = int(cfg["random_seed"])

    paths = cfg["paths"]
    raw_path = ROOT / paths["raw_csv"]
    df = ensure_raw_data(raw_path, paths.get("raw_download_url"))

    forbidden = forbidden_columns_present(df, cfg.get("forbidden_feature_substrings", []))
    if forbidden:
        raise ValueError(
            f"Refusing to run: potential leakage columns present: {forbidden}. "
            "Remove them from the source file."
        )

    X, y, ids = prepare_xy_ids(df)
    spl = stratified_train_val_test_split(
        X,
        y,
        ids,
        test_size=float(cfg["split"]["test_size"]),
        val_size=float(cfg["split"]["val_size"]),
        random_state=seed,
    )

    pre = build_preprocessor(spl["X_train"])
    X_train = fit_transform_train(pre, spl["X_train"])
    X_val = transform(pre, spl["X_val"])
    X_test = transform(pre, spl["X_test"])

    y_train = spl["y_train"].to_numpy()
    y_val = spl["y_val"].to_numpy()
    y_test = spl["y_test"].to_numpy()

    use_smote = cfg.get("smote", {}).get("enabled", True)
    if use_smote:
        sm = SMOTE(
            random_state=seed,
            sampling_strategy=cfg.get("smote", {}).get("sampling_strategy", "auto"),
        )
        X_train, y_train = sm.fit_resample(X_train, y_train)

    mcfg = cfg["models"]
    lr = train_logistic_regression(
        X_train,
        y_train,
        random_state=seed,
        max_iter=int(mcfg["logistic_regression"]["max_iter"]),
        class_weight=mcfg["logistic_regression"].get("class_weight"),
    )
    rf = train_random_forest(
        X_train,
        y_train,
        random_state=seed,
        n_estimators=int(mcfg["random_forest"]["n_estimators"]),
        max_depth=int(mcfg["random_forest"]["max_depth"]),
        min_samples_leaf=int(mcfg["random_forest"]["min_samples_leaf"]),
        class_weight=mcfg["random_forest"].get("class_weight"),
        n_jobs=int(mcfg["random_forest"].get("n_jobs", 1)),
    )

    p_lr_val = positive_class_proba(lr, X_val)
    p_rf_val = positive_class_proba(rf, X_val)
    ap_lr = average_precision_score(y_val, p_lr_val)
    ap_rf = average_precision_score(y_val, p_rf_val)
    auc_lr = roc_auc_score(y_val, p_lr_val)
    auc_rf = roc_auc_score(y_val, p_rf_val)

    if ap_rf >= ap_lr:
        primary_name = "random_forest"
        p_val, p_test = p_rf_val, positive_class_proba(rf, X_test)
    else:
        primary_name = "logistic_regression"
        p_val, p_test = p_lr_val, positive_class_proba(lr, X_test)

    bus = cfg["business"]
    dec = cfg["decision"]

    ts = cfg["threshold_search"]
    beta = float(ts.get("f_beta_beta", 1.0))
    t_fb, fb_score = best_fbeta_threshold(
        y_val, p_val, beta=beta, grid_size=int(ts.get("grid_size", 101))
    )

    t1, t2, val_nb = grid_search_tier_thresholds(
        y_val,
        p_val,
        churn_loss=float(bus["churn_loss_value"]),
        cost_medium=float(bus["cost_marketing_campaign"]),
        cost_high=float(bus["cost_retention_program"]),
        delta_medium=float(bus["delta_retain_prob_medium"]),
        delta_high=float(bus["delta_retain_prob_high"]),
        t1_min=float(dec["t1_min"]),
        t1_max=float(dec["t1_max"]),
        t2_min=float(dec["t2_min"]),
        t2_max=float(dec["t2_max"]),
        grid_steps=int(dec["grid_steps"]),
    )

    first_offer = t1 if t1 is not None else t2
    metrics = {
        "random_seed": seed,
        "primary_model": primary_name,
        "model_selection": {
            "validation_average_precision": {
                "logistic_regression": float(ap_lr),
                "random_forest": float(ap_rf),
            },
            "validation_roc_auc": {"logistic_regression": float(auc_lr), "random_forest": float(auc_rf)},
            "criterion": "higher validation average_precision (imbalanced churn)",
        },
        "leakage_checks": {
            "forbidden_columns_scanned": cfg.get("forbidden_feature_substrings", []),
            "preprocessing_fit_on": "train_only",
            "smote_applied_to": "train_only_after_preprocessing" if use_smote else "disabled",
            "split_order": "stratified_train_val_test_before_fit",
        },
        "validation": {
            "tier_thresholds": {
                "t1": t1,
                "t2": t2,
                "net_benefit_per_customer_vs_baseline_model": val_nb,
            },
            "binary_fbeta_optimal": {
                "threshold": t_fb,
                "fbeta": fb_score,
                "beta": beta,
            },
        },
        "test": {
            "classification_at_fbeta_threshold": classification_metrics_at_threshold(
                y_test, p_test, t_fb
            ),
            "classification_at_any_intervention": classification_metrics_at_threshold(
                y_test, p_test, first_offer
            ) if first_offer is not None else None,
            "classification_at_t2_high_tier": classification_metrics_at_threshold(
                y_test, p_test, t2
            ) if t2 is not None else None,
            "calibration": compute_calibration_bins(y_test, p_test, n_bins=10),
            "ranking_scores": roc_pr_scalar_summary(y_test, p_test),
        },
    }

    tier_df = assign_tiers(p_test, t1, t2)
    pred_df = pd.DataFrame(
        {
            "customer_id": spl["id_test"].values,
            "y_true_churn": y_test,
            "churn_proba": p_test,
            "primary_model": primary_name,
        }
    )
    dec_out = pd.DataFrame(
        {
            "customer_id": spl["id_test"].values,
            "churn_proba": p_test,
            "risk_tier": tier_df["risk_tier"].values,
            "recommended_action": tier_df["recommended_action"].values,
            "threshold_t1": t1,
            "threshold_t2": t2,
        }
    )

    impact = summarize_portfolio_impact(
        y_true=y_test.tolist(),
        actions=dec_out["recommended_action"].tolist(),
        churn_loss_value=float(bus["churn_loss_value"]),
        cost_marketing_campaign=float(bus["cost_marketing_campaign"]),
        cost_retention_program=float(bus["cost_retention_program"]),
        delta_retain_prob_medium=float(bus["delta_retain_prob_medium"]),
        delta_retain_prob_high=float(bus["delta_retain_prob_high"]),
    )
    metrics["business_portfolio_summary_test"] = impact

    out_dir = ROOT / paths["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_report(pred_df, out_dir / "predictions.csv")
    write_report(dec_out, out_dir / "decisions.csv")
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, allow_nan=False)

    return metrics


if __name__ == "__main__":
    limit_ingest()
    main()
    print("OK: wrote outputs/predictions.csv, outputs/decisions.csv, outputs/metrics.json")
