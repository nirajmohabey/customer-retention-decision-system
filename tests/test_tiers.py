import pandas as pd
import pytest

from decision_engine.rules import assign_tiers


def test_boundaries_and_disabled_actions():
    risk = pd.Series([0, .25, .75, 1], index=[8, 9, 4, 6])
    low, mid, high = "no_action", "marketing_campaign", "retention_program"
    for t1, t2, expected in [(None, None, [low]*4), (.25, None, [low, mid, mid, mid]),
                             (.25, .75, [low, mid, high, high])]:
        result = assign_tiers(risk, t1, t2)
        assert result.index.equals(risk.index)
        assert result.recommended_action.tolist() == expected


@pytest.mark.parametrize("scores, a, b", [([float("nan")], .1, .5), ([1.1], None, None),
                                        ([.5], None, 1.1), ([.5], .3, .3)])
def test_invalid_tiers(scores, a, b):
    with pytest.raises(ValueError):
        assign_tiers(scores, a, b)
