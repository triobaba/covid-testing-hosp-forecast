"""Rolling-origin experiment: models refitted every week on the recent past.

For every province, horizon and forecast origin, three forecasts of occupancy are made using
only information available at the origin: persistence, a model of occupancy growth alone, and
the same model with case growth added. Errors are pooled by period and the paired gain from
adding cases is bootstrapped. Descriptive statistics on the cases-to-occupancy relationship
are computed alongside.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from . import __version__
from .bootstrap import block_bootstrap_mean
from .config import (
    CASES_PER,
    DATA_DIR,
    END,
    FIRST_RESTRICTION,
    FIT_WINDOW_WEEKS,
    HORIZONS,
    LAST_TIGHTENING,
    OUTPUT_DIR,
    PROVINCES,
    SEED,
    START,
)
from .data import weekly_series
from .features import (
    WeeklyFeatures,
    abs_pct_error,
    build_features,
    fit_least_squares,
    future_occ_growth,
    growth_design,
    occupancy_design,
)
from .periods import period_labels, period_masks, transition_weeks

FORECASTS_FILE = "forecasts.csv"
RESULTS_FILE = "results.json"


def descriptive_stats(features: WeeklyFeatures, province: str) -> dict[str, float | int]:
    """Occupancy per reported case, and case-growth/occupancy-growth correlations, by period."""
    pre, post = period_masks(features.index, province)
    # occupancy this week per CASES_PER reported cases the week before
    ratio = features.occ[1:] / features.cases[:-1] * CASES_PER
    stats: dict[str, float | int] = {
        "weeks": len(features),
        "transition_weeks": transition_weeks(features.index, province),
        "occ_per_1000_cases_pre_median": float(np.median(ratio[pre[1:]])),
        "occ_per_1000_cases_post_median": float(np.median(ratio[post[1:]])),
    }
    for h in HORIZONS:
        future = future_occ_growth(features, h)
        for name, mask in (("pre", pre), ("post", post)):
            ok = mask & ~np.isnan(features.case_growth) & ~np.isnan(future)
            corr = np.corrcoef(features.case_growth[ok], future[ok])[0, 1]
            stats[f"corr_casegrowth_occgrowth_h{h}_{name}"] = float(corr)
    return stats


def rolling_forecasts(features: WeeklyFeatures, province: str) -> list[dict]:
    """Absolute percentage errors of the three rolling models at every origin and horizon."""
    labels = period_labels(features.index, province)
    rows = []
    for h in HORIZONS:
        for t in range(FIT_WINDOW_WEEKS + h + 1, len(features) - h):
            # training origins s whose target s + h is already observed at time t
            train = np.arange(t - h - FIT_WINDOW_WEEKS + 1, t - h + 1)
            train = train[train >= 1]
            target = features.log_occ[train + h] - features.log_occ[train]
            b_occ = fit_least_squares(occupancy_design(features, train), target)
            b_cas = fit_least_squares(growth_design(features, train), target)

            now = np.array([t])
            truth = features.occ[t + h]
            forecasts = {
                "persistence": features.occ[t],
                "occupancy_only": np.exp(
                    features.log_occ[t] + (occupancy_design(features, now) @ b_occ)[0]
                ),
                "with_cases": np.exp(
                    features.log_occ[t] + (growth_design(features, now) @ b_cas)[0]
                ),
            }
            for model, value in forecasts.items():
                rows.append(
                    {
                        "prov": province,
                        "h": h,
                        "origin": features.index[t],
                        "model": model,
                        "period": labels[t],
                        "abs_pct_err": float(abs_pct_error(value, truth)),
                    }
                )
    return rows


def _environment() -> dict[str, str]:
    return {
        "hosp_forecast": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
    }


def run(data_dir: Path = DATA_DIR, output_dir: Path = OUTPUT_DIR) -> dict:
    """Run the rolling experiment, write ``forecasts.csv`` and ``results.json``, return results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    descriptive: dict[str, dict] = {}
    for province in PROVINCES:
        features = build_features(weekly_series(province, data_dir))
        descriptive[province] = descriptive_stats(features, province)
        rows.extend(rolling_forecasts(features, province))

    errors = pd.DataFrame(rows)
    errors = errors[errors.period != "transition"]
    errors.to_csv(output_dir / FORECASTS_FILE, index=False)

    summary = (
        errors.groupby(["period", "h", "model"])
        .abs_pct_err.agg(["median", "mean", "count"])
        .round(2)
    )

    rng = np.random.default_rng(SEED)
    gain: dict[str, dict] = {}
    for (period, h), sub in errors.groupby(["period", "h"]):
        paired = sub.pivot_table(index=["prov", "origin"], columns="model", values="abs_pct_err")
        diff = paired.with_cases - paired.occupancy_only
        est, lo, hi, n = block_bootstrap_mean(diff, rng)
        gain[f"{period}_h{h}"] = {
            "mean_diff_pctpts": round(est, 2),
            "ci95": [round(lo, 2), round(hi, 2)],
            "n": n,
        }

    results = {
        "provinces": PROVINCES,
        "window": [str(START.date()), str(END.date())],
        "first": {k: str(v.date()) for k, v in FIRST_RESTRICTION.items()},
        "last": {k: str(v.date()) for k, v in LAST_TIGHTENING.items()},
        "fit_window_weeks": FIT_WINDOW_WEEKS,
        "environment": _environment(),
        "descriptive": descriptive,
        "summary": {f"{a}|h{b}|{c}": dict(v) for (a, b, c), v in summary.iterrows()},
        "with_cases_minus_occupancy_only": gain,
    }
    with open(output_dir / RESULTS_FILE, "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    return results
