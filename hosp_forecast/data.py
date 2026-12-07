"""Load the CovidTimelineCanada files and build weekly series per province.

Weekly cases are the sum of new cases over the week, and weekly occupancy is the mean of the
daily occupancy. Weeks run Monday to Sunday and are labelled by their Monday.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pandas as pd

from .config import CASES_FILE, DATA_DIR, END, OCCUPANCY_FILE, START


@cache
def _load_raw(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = Path(data_dir)
    cases = pd.read_csv(base / CASES_FILE, parse_dates=["date"])
    occupancy = pd.read_csv(base / OCCUPANCY_FILE, parse_dates=["date"])
    return cases, occupancy


def load_raw(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the raw cumulative-cases and hospital-occupancy tables, cached per directory."""
    return _load_raw(str(data_dir))


def weekly_series(province: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Weekly cases and occupancy for one province over the study window.

    Returns a frame indexed by week-start Monday with columns ``cases`` and ``occ``. Raises
    ``ValueError`` if any week inside the window is missing, because the forecasting code
    assumes consecutive weeks when it computes growth rates and looks ahead by horizon.
    """
    cases, occupancy = load_raw(data_dir)

    cumulative = cases[cases.region == province].set_index("date").value
    cumulative = cumulative.reindex(
        pd.date_range(cumulative.index.min(), cumulative.index.max())
    ).ffill()
    weekly_cases = cumulative.diff().resample("W-SUN").sum()

    daily_occ = occupancy[occupancy.region == province].set_index("date").value
    weekly_occ = daily_occ.resample("W-SUN").mean()

    frame = pd.DataFrame({"cases": weekly_cases, "occ": weekly_occ})
    frame.index = frame.index - pd.Timedelta(days=6)  # label by Monday
    frame = frame.loc[START:END].dropna()
    frame = frame[(frame.cases > 0) & (frame.occ > 0)]
    _require_contiguous_weeks(frame, province)
    return frame


def _require_contiguous_weeks(frame: pd.DataFrame, province: str) -> None:
    gaps = frame.index.to_series().diff().dropna()
    bad = gaps[gaps != pd.Timedelta(days=7)]
    if not bad.empty:
        first = bad.index[0].date()
        raise ValueError(
            f"{province}: weekly series is not contiguous; first gap before week {first}"
        )
