"""Optional retention actions from model risk scores."""

from __future__ import annotations

import pandas as pd


def assign_tiers(proba: pd.Series | list, t1: float | None, t2: float | None) -> pd.DataFrame:
    """
    Low: no proactive spend.
    Medium: light marketing / offer.
    High: expensive retention intervention.
    """
    p = pd.Series(proba, dtype=float)
    tier = pd.Series(index=p.index, dtype=object)
    action = pd.Series(index=p.index, dtype=object)
    if not p.between(0, 1).all():
        raise ValueError("Risk scores must be finite probabilities")
    if t1 is not None and not 0 <= t1 <= 1:
        raise ValueError("Invalid marketing threshold")
    if t2 is not None and not 0 <= t2 <= 1:
        raise ValueError("Invalid retention threshold")
    if t1 is not None and t2 is not None and t1 >= t2:
        raise ValueError("Marketing must start below the high tier")
    mask_high = p >= t2 if t2 is not None else pd.Series(False, index=p.index)
    mask_mid = (p >= t1) & ~mask_high if t1 is not None else pd.Series(False, index=p.index)
    mask_low = ~(mask_mid | mask_high)
    tier.loc[mask_low] = "low_risk"
    tier.loc[mask_mid] = "medium_risk"
    tier.loc[mask_high] = "high_risk"
    action.loc[mask_low] = "no_action"
    action.loc[mask_mid] = "marketing_campaign"
    action.loc[mask_high] = "retention_program"
    return pd.DataFrame({"churn_proba": p, "risk_tier": tier, "recommended_action": action})
