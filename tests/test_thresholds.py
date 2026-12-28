"""Business-policy tests on synthetic validation scores."""

import numpy as np
import pytest

from decision_engine.rules import assign_tiers
from evaluation.thresholds import (
    grid_search_tier_thresholds,
    tier_net_benefit_per_customer,
)


def choose(labels, scores, **changes):
    params = {
        "churn_loss": 650,
        "cost_medium": 12,
        "cost_high": 120,
        "delta_medium": 0.08,
        "delta_high": 0.22,
        "t1_min": 0.2,
        "t1_max": 0.6,
        "t2_min": 0.75,
        "t2_max": 0.85,
        "grid_steps": 2,
        **changes,
    }
    y, p = np.asarray(labels), np.asarray(scores)
    t1, t2, score = grid_search_tier_thresholds(y, p, **params)
    assert score == pytest.approx(
        tier_net_benefit_per_customer(
            y,
            p,
            t1,
            t2,
            churn_loss_value=params["churn_loss"],
            cost_marketing_campaign=params["cost_medium"],
            cost_retention_program=params["cost_high"],
            delta_retain_prob_medium=params["delta_medium"],
            delta_retain_prob_high=params["delta_high"],
        )
    )
    return t1, t2, score


def test_default_costs_disable_dominated_high_tier_even_at_probability_one():
    t1, t2, score = choose([1, 1], [0.98, 1.0])
    assert t1 is not None and t2 is None
    assert score == 40
    actions = assign_tiers([0.98, 1.0], t1, t2)["recommended_action"]
    assert actions.tolist() == ["marketing_campaign", "marketing_campaign"]


@pytest.mark.parametrize("labels", [[0, 0], [1, 1]])
def test_no_intervention_beats_losses_and_break_even_spend(labels):
    assert choose(labels, [0.99, 1], cost_medium=52, cost_high=200) == (None, None, 0)


def test_three_tier_policy_wins_when_high_is_worth_the_extra_spend():
    t1, t2, score = choose(
        [0, 1, 1],
        [0.05, 0.5, 0.98],
        churn_loss=100,
        delta_medium=0.2,
        cost_high=45,
        delta_high=0.8,
    )
    assert t1 == 0.2 and t2 is not None
    assert score == pytest.approx((8 + 35) / 3)


def test_equal_benefit_prefers_the_lower_total_spend_across_thresholds():
    t1, t2, score = choose(
        [1, 0, 1], [0.5, 0.5, 0.99], churn_loss=100, cost_medium=10, delta_medium=0.2
    )
    assert (t1, t2) == (0.6, None)
    assert score == pytest.approx(10 / 3)


def test_equal_benefit_prefers_lower_spend_even_if_high_is_cheaper():
    _, t2, score = choose(
        [1],
        [1.0],
        churn_loss=100,
        cost_medium=20,
        cost_high=10,
        delta_medium=0.4,
        delta_high=0.3,
    )
    assert t2 is not None and score == 20


def test_when_validation_never_uses_high_tier_leave_it_disabled():
    t1, t2, score = choose([1], [0.5])
    assert (t1, t2, score) == (0.2, None, 40)


def test_marketing_can_win_when_no_ordered_threshold_pair_exists():
    result = choose([1], [0.2], t2_min=0.1, t2_max=0.2)
    assert result == (0.2, None, 40)


def test_invalid_search_inputs_do_not_silently_disable_all_actions():
    with pytest.raises(ValueError, match="same length"):
        choose([1], [0.2, 0.3])
    with pytest.raises(ValueError, match="grid_steps"):
        choose([1], [0.2], grid_steps=0)


def test_high_only_removes_a_forced_loss_on_marketing():
    a, b, benefit = choose(
        [0, 1], [0.60, 0.95], t1_max=0.55, churn_loss=100, cost_high=45, delta_high=0.8
    )
    assert a is None and b is not None
    assert benefit == 17.5
    actions = assign_tiers([0.60, b, 0.95], a, b).recommended_action
    assert actions.tolist() == ["no_action", "retention_program", "retention_program"]


@pytest.mark.parametrize("params", [
    {"t1_max": 1.2}, {"t2_min": 0.95}, {"cost_high": float("nan")},
    {"churn_loss": float("inf")}, {"cost_medium": -1}, {"delta_medium": 1.01},
])
def test_invalid_economics_and_grids_fail_closed(params):
    with pytest.raises(ValueError):
        choose([1], [0.99], **params)
