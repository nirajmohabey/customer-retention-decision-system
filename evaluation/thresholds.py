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


def _tier_impact(
    y_true: np.ndarray,
    y_score: np.ndarray,
    t1: float | None,
    t2: float | None,
    **assumptions: float,
) -> tuple[float, float]:
    if len(y_true) != len(y_score):
        raise ValueError("Labels and scores must have the same length")
    tier_df = assign_tiers(pd.Series(y_score, dtype=float), t1, t2)
    summary = summarize_portfolio_impact(
        y_true=y_true.tolist(),
        actions=tier_df["recommended_action"].tolist(),
        **assumptions,
    )
    n = len(y_true)
    net = float(summary["net_benefit_vs_no_spend_model"]) / n if n else 0.0
    return net, float(summary["total_intervention_cost"])


def tier_net_benefit_per_customer(
    y_true: np.ndarray,
    y_score: np.ndarray,
    t1: float | None,
    t2: float | None,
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
    net, _ = _tier_impact(
        y_true,
        y_score,
        t1,
        t2,
        churn_loss_value=churn_loss_value,
        cost_marketing_campaign=cost_marketing_campaign,
        cost_retention_program=cost_retention_program,
        delta_retain_prob_medium=delta_retain_prob_medium,
        delta_retain_prob_high=delta_retain_prob_high,
    )
    return net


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
) -> tuple[float | None, float | None, float]:
    """Maximize validation net per customer, breaking ties by lower total spend.

    A None threshold disables its action. On ties in both net value and
    spend prefer a policy with fewer enabled interventions.
    """
    if grid_steps < 1:
        raise ValueError("grid_steps must be positive")
    if not 0 <= t1_min <= t1_max <= 1 or not 0 <= t2_min <= t2_max <= 1:
        raise ValueError("Threshold bounds must be ordered probabilities")
    if not all(np.isfinite(v) and v >= 0 for v in (churn_loss, cost_medium, cost_high)):
        raise ValueError("Loss and costs must be finite and nonnegative")
    if not all(-1 <= v <= 1 for v in (delta_medium, delta_high)):
        raise ValueError("Invalid retention probability change")
    if not len(y_true) or not np.isin(y_true, [0, 1]).all():
        raise ValueError("Expected nonempty binary labels")
    t1_grid = np.linspace(t1_min, t1_max, grid_steps).tolist()
    t2_grid = np.linspace(t2_min, t2_max, grid_steps).tolist()
    best = (0.0, 0.0, 0)
    best_pair = (None, None)
    for b in [None, *t2_grid]:
        for a in [None, *t1_grid]:
            if a is None and b is None:
                continue
            if a is not None and b is not None and a >= b:
                continue
            score, spend = _tier_impact(
                y_true,
                y_score,
                a,
                b,
                churn_loss_value=churn_loss,
                cost_marketing_campaign=cost_medium,
                cost_retention_program=cost_high,
                delta_retain_prob_medium=delta_medium,
                delta_retain_prob_high=delta_high,
            )
            candidate = (score, -spend, -sum(t is not None for t in (a, b)))
            if candidate > best:
                best = candidate
                best_pair = (a, b)
    return best_pair[0], best_pair[1], best[0]
