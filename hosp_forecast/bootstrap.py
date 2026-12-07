"""Moving-block bootstrap for the paired error difference between two models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BLOCK_LENGTH_WEEKS, BOOTSTRAP_REPLICATES


def block_bootstrap_mean(
    diff: pd.Series,
    rng: np.random.Generator,
    replicates: int = BOOTSTRAP_REPLICATES,
    block_length: int = BLOCK_LENGTH_WEEKS,
) -> tuple[float, float, float, int]:
    """Mean of ``diff`` with a 95% moving-block bootstrap interval over weeks.

    ``diff`` is indexed by ``(province, origin_week)``. Weeks are the resampling unit so that
    the four provinces' forecasts for the same week stay together; blocks of consecutive weeks
    are drawn with replacement and the mean is recomputed over the weeks drawn.

    Returns ``(estimate, lower, upper, n)``.
    """
    weeks = np.array(sorted(set(diff.index.get_level_values(1))))
    estimate = float(diff.mean())

    by_week_sum = diff.groupby(level=1).sum().reindex(weeks).fillna(0).to_numpy()
    by_week_n = diff.groupby(level=1).size().reindex(weeks).fillna(0).to_numpy()
    n_weeks = len(weeks)
    n_blocks = int(np.ceil(n_weeks / block_length))

    samples = []
    for _ in range(replicates):
        starts = rng.integers(0, n_weeks - block_length + 1, size=n_blocks)
        picked = np.concatenate([np.arange(s, s + block_length) for s in starts])[:n_weeks]
        samples.append(by_week_sum[picked].sum() / by_week_n[picked].sum())

    lower, upper = np.percentile(samples, [2.5, 97.5])
    return estimate, float(lower), float(upper), int(len(diff))
