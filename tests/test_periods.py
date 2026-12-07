import numpy as np
import pandas as pd
import pytest

from hosp_forecast.config import FIRST_RESTRICTION, LAST_TIGHTENING, PROVINCES
from hosp_forecast.data import weekly_series
from hosp_forecast.periods import period_labels, period_masks, transition_weeks

EXPECTED_TRANSITION_WEEKS = {"ON": 1, "QC": 1, "AB": 3, "BC": 5}


@pytest.mark.parametrize("province", PROVINCES)
def test_transition_week_counts_match_the_readme(province):
    index = weekly_series(province).index
    assert transition_weeks(index, province) == EXPECTED_TRANSITION_WEEKS[province]


@pytest.mark.parametrize("province", PROVINCES)
def test_periods_partition_the_weeks(province):
    index = weekly_series(province).index
    pre, post = period_masks(index, province)
    assert not (pre & post).any()
    labels = period_labels(index, province)
    assert set(labels) == {"pre", "transition", "post"}
    assert (labels == "pre").sum() == pre.sum()
    assert (labels == "post").sum() == post.sum()
    # pre weeks come first, then transition, then post
    changes = np.flatnonzero(labels[1:] != labels[:-1])
    assert list(labels[changes + 1]) == ["transition", "post"]


@pytest.mark.parametrize("province", PROVINCES)
def test_boundaries_follow_the_policy_dates(province):
    index = weekly_series(province).index
    pre, post = period_masks(index, province)
    last_pre_week_end = index[pre][-1] + pd.Timedelta(days=6)
    assert last_pre_week_end < FIRST_RESTRICTION[province]
    assert index[post][0] >= LAST_TIGHTENING[province]
    assert index[post][0] - pd.Timedelta(days=7) < LAST_TIGHTENING[province]
