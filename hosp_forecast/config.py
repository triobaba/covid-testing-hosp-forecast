"""Study settings: provinces, policy dates, model parameters and file locations.

Every number that shapes the analysis lives here so that the method is visible in one place.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"

CASES_FILE = "cases_pt.csv"
OCCUPANCY_FILE = "hospitalizations_pt.csv"

PROVINCES = ["ON", "QC", "AB", "BC"]

# Study window. Weeks are labelled by their Monday; both bounds are Mondays.
START = pd.Timestamp("2020-07-06")
END = pd.Timestamp("2023-06-26")

# Dates on which each province restricted publicly funded PCR testing. Sources in the README.
# FIRST_RESTRICTION: first move to reserve PCR testing for high-risk groups.
# LAST_TIGHTENING: last tightening within the period studied.
# The pre-restriction period is the weeks ending before FIRST_RESTRICTION, the post-restriction
# period is the weeks starting on or after LAST_TIGHTENING, and weeks in between are a transition
# that is left out of both.
FIRST_RESTRICTION = {
    "ON": pd.Timestamp("2021-12-31"),
    "QC": pd.Timestamp("2022-01-04"),
    "AB": pd.Timestamp("2021-12-23"),
    "BC": pd.Timestamp("2021-12-28"),
}
LAST_TIGHTENING = {
    "ON": pd.Timestamp("2021-12-31"),
    "QC": pd.Timestamp("2022-01-04"),
    "AB": pd.Timestamp("2022-01-10"),
    "BC": pd.Timestamp("2022-01-25"),
}

# Forecasting setup.
HORIZONS = (1, 2, 3)  # weeks ahead
FIT_WINDOW_WEEKS = 12  # rolling models are refitted on this many past weeks

# Bootstrap for the rolling comparison.
SEED = 20261201
BOOTSTRAP_REPLICATES = 2000
BLOCK_LENGTH_WEEKS = 6

# Descriptive ratio: occupied beds per this many weekly reported cases.
CASES_PER = 1000

# Province shown in panel A of the figure.
FIGURE_PROVINCE = "ON"
