"""Threshold tuning on validation only (no test peeking)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score

from decision_engine.business import summarize_portfolio_impact
from decision_engine.rules import assign_tiers


def best_fbeta_threshold(
    y_true: np.ndarray, y_score: np.ndarray, *, beta: float, grid_size: int = 101
) -> tuple[float, float]:
    thresholds = np.linspace(0.0, 1.0, grid_size)
    best_t, best_score = 0.5, -1.0
    for t in thresholds:
        y_pred = (y_score >= t).astype(np.int8)
        s = fbeta_score(y_true, y_pred, beta=beta, zero_division=0)
        if s > best_score:
            best_score, best_t = s, float(t)
    return best_t, best_score


def tier_net_benefit_per_customer(
    y_true: np.ndarray,
    y_score: np.ndarray,
    t1: float,
    t2: float,
    *,
    churn_loss_value: float,
    cost_marketing_campaign: float,
    cost_retention_program: float,
    delta_retain_prob_medium: float,
    delta_retain_prob_high: float,
) -> float:
    """
    Same P&L definition as outputs/business_portfolio_summary (intervention cost vs
    modeled incremental value on churners), averaged over the cohort.
    """
    tier_df = assign_tiers(pd.Series(y_score, dtype=float), t1, t2)
    summary = summarize_portfolio_impact(
        y_true=y_true.tolist(),
        actions=tier_df["recommended_action"].tolist(),
        churn_loss_value=churn_loss_value,
        cost_marketing_campaign=cost_marketing_campaign,
        cost_retention_program=cost_retention_program,
        delta_retain_prob_medium=delta_retain_prob_medium,
        delta_retain_prob_high=delta_retain_prob_high,
    )
    n = len(y_true)
    return float(summary["net_benefit_vs_no_spend_model"]) / n if n else 0.0


def grid_search_tier_thresholds(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    churn_loss: float,
    cost_medium: float,
    cost_high: float,
    delta_medium: float,
    delta_high: float,
    t1_min: float,
    t1_max: float,
    t2_min: float,
    t2_max: float,
    grid_steps: int,
) -> tuple[float, float, float]:
    t1_grid = np.linspace(t1_min, t1_max, grid_steps)
    t2_grid = np.linspace(t2_min, t2_max, grid_steps)
    best_score = -np.inf
    best_pair = (t1_min, t2_max)
    for a in t1_grid:
        for b in t2_grid:
            if a >= b - 1e-6:
                continue
            score = tier_net_benefit_per_customer(
                y_true,
                y_score,
                float(a),
                float(b),
                churn_loss_value=churn_loss,
                cost_marketing_campaign=cost_medium,
                cost_retention_program=cost_high,
                delta_retain_prob_medium=delta_medium,
                delta_retain_prob_high=delta_high,
            )
            if score > best_score:
                best_score = score
                best_pair = (float(a), float(b))
    return best_pair[0], best_pair[1], float(best_score)
