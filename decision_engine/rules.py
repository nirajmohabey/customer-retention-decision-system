"""Three-tier retention policy from calibrated risk scores."""

from __future__ import annotations

import pandas as pd


def assign_tiers(proba: pd.Series | list, t1: float, t2: float) -> pd.DataFrame:
    """
    Low: no proactive spend.
    Medium: light marketing / offer.
    High: expensive retention intervention.
    """
    p = pd.Series(proba, dtype=float)
    tier = pd.Series(index=p.index, dtype=object)
    action = pd.Series(index=p.index, dtype=object)
    mask_low = p < t1
    mask_mid = (p >= t1) & (p < t2)
    mask_high = p >= t2
    tier.loc[mask_low] = "low_risk"
    tier.loc[mask_mid] = "medium_risk"
    tier.loc[mask_high] = "high_risk"
    action.loc[mask_low] = "no_action"
    action.loc[mask_mid] = "marketing_campaign"
    action.loc[mask_high] = "retention_program"
    return pd.DataFrame({"churn_proba": p, "risk_tier": tier, "recommended_action": action})
