"""Assign each week to the pre-restriction, transition or post-restriction period."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FIRST_RESTRICTION, LAST_TIGHTENING


def period_masks(index: pd.DatetimeIndex, province: str) -> tuple[np.ndarray, np.ndarray]:
    """Boolean ``(pre, post)`` masks over week-start Mondays.

    A week is "pre" if it ends (Sunday) before the province's first restriction, and "post" if
    it starts on or after the province's last tightening. Weeks that are neither are the
    transition and are excluded from both periods.
    """
    week_end = index + pd.Timedelta(days=6)
    pre = np.asarray(week_end < FIRST_RESTRICTION[province])
    post = np.asarray(index >= LAST_TIGHTENING[province])
    return pre, post


def period_labels(index: pd.DatetimeIndex, province: str) -> np.ndarray:
    """``"pre"``, ``"post"`` or ``"transition"`` for every week."""
    pre, post = period_masks(index, province)
    return np.where(pre, "pre", np.where(post, "post", "transition"))


def transition_weeks(index: pd.DatetimeIndex, province: str) -> int:
    """Number of weeks excluded from both periods."""
    pre, post = period_masks(index, province)
    return int((~pre & ~post).sum())
