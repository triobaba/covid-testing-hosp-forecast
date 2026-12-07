"""Log series, growth rates and design matrices shared by both experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WeeklyFeatures:
    """Arrays derived from one province's weekly series, all aligned to ``index``."""

    index: pd.DatetimeIndex
    occ: np.ndarray
    cases: np.ndarray
    log_occ: np.ndarray
    log_cases: np.ndarray
    occ_growth: np.ndarray  # one-week change in log occupancy; NaN in the first week
    case_growth: np.ndarray  # one-week change in log cases; NaN in the first week

    def __len__(self) -> int:
        return len(self.index)


def build_features(frame: pd.DataFrame) -> WeeklyFeatures:
    """Compute log levels and one-week log changes from a weekly ``cases``/``occ`` frame."""
    occ = frame.occ.to_numpy(dtype=float)
    cases = frame.cases.to_numpy(dtype=float)
    log_occ = np.log(occ)
    log_cases = np.log(cases)
    return WeeklyFeatures(
        index=frame.index,
        occ=occ,
        cases=cases,
        log_occ=log_occ,
        log_cases=log_cases,
        occ_growth=np.r_[np.nan, np.diff(log_occ)],
        case_growth=np.r_[np.nan, np.diff(log_cases)],
    )


def future_occ_growth(features: WeeklyFeatures, horizon: int) -> np.ndarray:
    """Change in log occupancy from each week to ``horizon`` weeks later; NaN where unknown."""
    out = np.full(len(features), np.nan)
    out[:-horizon] = features.log_occ[horizon:] - features.log_occ[:-horizon]
    return out


def occupancy_design(features: WeeklyFeatures, rows: np.ndarray) -> np.ndarray:
    """Intercept and recent occupancy growth."""
    return np.c_[np.ones(len(rows)), features.occ_growth[rows]]


def growth_design(features: WeeklyFeatures, rows: np.ndarray) -> np.ndarray:
    """Intercept, recent occupancy growth and recent case growth."""
    return np.c_[np.ones(len(rows)), features.occ_growth[rows], features.case_growth[rows]]


def level_design(features: WeeklyFeatures, rows: np.ndarray) -> np.ndarray:
    """Intercept and current log cases."""
    return np.c_[np.ones(len(rows)), features.log_cases[rows]]


def fit_least_squares(design: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Ordinary least-squares coefficients."""
    return np.linalg.lstsq(design, target, rcond=None)[0]


def abs_pct_error(forecast: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.abs(forecast - truth) / truth * 100
