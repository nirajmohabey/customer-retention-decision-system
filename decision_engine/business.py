"""Business accounting under explicit assumptions (illustrative dollars)."""

from __future__ import annotations

from typing import Any


def summarize_portfolio_impact(
    *,
    y_true: list[int] | Any,
    actions: list[str],
    churn_loss_value: float,
    cost_marketing_campaign: float,
    cost_retention_program: float,
    delta_retain_prob_medium: float,
    delta_retain_prob_high: float,
) -> dict:
    """
    Retrospective / planning-style summary on a labeled holdout.

    Interpretation:
    - For customers who actually churned (y=1), we assume an intervention could
      reduce realized loss by churn_loss_value * delta_retain_* compared to doing nothing.
    - For customers who did not churn (y=0), intervention spend is treated as cost
      with no offsetting retention benefit in this simple model (wasted touch cost).

    This is a **scenario calculator**, not proof of causal lift. Field A/B tests
    are required to validate deltas.
    """
    n = len(y_true)
    total_intervention_cost = 0.0
    estimated_retained_value = 0.0
    counts = {"no_action": 0, "marketing_campaign": 0, "retention_program": 0}

    for i in range(n):
        a = actions[i]
        y = int(y_true[i])
        counts[a] = counts.get(a, 0) + 1
        if a == "no_action":
            continue
        if a == "marketing_campaign":
            total_intervention_cost += cost_marketing_campaign
            if y == 1:
                estimated_retained_value += churn_loss_value * delta_retain_prob_medium
        elif a == "retention_program":
            total_intervention_cost += cost_retention_program
            if y == 1:
                estimated_retained_value += churn_loss_value * delta_retain_prob_high

    net_benefit = estimated_retained_value - total_intervention_cost
    roi = (net_benefit / total_intervention_cost) if total_intervention_cost > 0 else None

    return {
        "assumptions": {
            "churn_loss_value": churn_loss_value,
            "cost_marketing_campaign": cost_marketing_campaign,
            "cost_retention_program": cost_retention_program,
            "delta_retain_prob_medium": delta_retain_prob_medium,
            "delta_retain_prob_high": delta_retain_prob_high,
            "note": "Deltas are incremental retain probability vs no action, not validated causally here.",
        },
        "cohort_size": n,
        "action_counts": counts,
        "total_intervention_cost": round(total_intervention_cost, 2),
        "estimated_incremental_retained_value": round(estimated_retained_value, 2),
        "net_benefit_vs_no_spend_model": round(net_benefit, 2),
        "roi": None if roi is None else round(roi, 4),
    }
