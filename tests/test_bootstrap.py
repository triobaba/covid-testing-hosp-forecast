import numpy as np
import pandas as pd

from hosp_forecast.bootstrap import block_bootstrap_mean


def _paired_series(seed: int = 1, provinces=("A", "B"), n_weeks: int = 40) -> pd.Series:
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2021-01-04", periods=n_weeks, freq="7D")
    index = pd.MultiIndex.from_product([provinces, weeks], names=["prov", "origin"])
    return pd.Series(rng.normal(-3.0, 2.0, size=len(index)), index=index)


def test_same_seed_gives_identical_interval():
    diff = _paired_series()
    a = block_bootstrap_mean(diff, np.random.default_rng(7), replicates=200)
    b = block_bootstrap_mean(diff, np.random.default_rng(7), replicates=200)
    assert a == b


def test_estimate_is_the_plain_mean_and_lies_inside_the_interval():
    diff = _paired_series()
    est, lo, hi, n = block_bootstrap_mean(diff, np.random.default_rng(0), replicates=500)
    assert est == float(diff.mean())
    assert lo <= est <= hi
    assert n == len(diff)


def test_constant_difference_has_zero_width_interval():
    diff = _paired_series()
    diff[:] = -2.5
    est, lo, hi, _ = block_bootstrap_mean(diff, np.random.default_rng(0), replicates=100)
    assert est == lo == hi == -2.5
