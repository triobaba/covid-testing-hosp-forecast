"""Frozen experiment: models fitted once before the restriction and applied unchanged after.

Growth model:  change in log occupancy over h weeks ~ recent occupancy growth + recent case growth.
Level model:   log occupancy h weeks ahead ~ log weekly cases now.
Persistence:   occupancy stays at its current value.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, HORIZONS, OUTPUT_DIR, PROVINCES
from .data import weekly_series
from .features import (
    WeeklyFeatures,
    abs_pct_error,
    build_features,
    fit_least_squares,
    growth_design,
    level_design,
)
from .periods import period_masks

FORECASTS_FILE = "frozen_forecasts.csv"
RESULTS_FILE = "frozen_results.json"


def frozen_forecasts(features: WeeklyFeatures, province: str) -> tuple[list[dict], dict]:
    """Per-forecast errors and the level model's post-restriction forecast-to-actual ratios."""
    rows = []
    level_ratio: dict[str, float] = {}
    log_occ = features.log_occ
    pre_mask, post_mask = period_masks(features.index, province)
    for h in HORIZONS:
        origins = np.arange(1, len(features) - h)
        pre = origins[pre_mask[origins + h]]  # targets fully before the first restriction
        post = origins[post_mask[origins]]  # origins on or after the last tightening

        b_growth = fit_least_squares(growth_design(features, pre), log_occ[pre + h] - log_occ[pre])
        b_level = fit_least_squares(level_design(features, pre), log_occ[pre + h])

        for period, rows_idx in (("pre_insample", pre), ("post", post)):
            truth = features.occ[rows_idx + h]
            forecasts = {
                "growth_frozen": np.exp(
                    log_occ[rows_idx] + growth_design(features, rows_idx) @ b_growth
                ),
                "level_frozen": np.exp(level_design(features, rows_idx) @ b_level),
                "persistence": features.occ[rows_idx],
            }
            for model, values in forecasts.items():
                errors = abs_pct_error(values, truth)
                for origin, err in zip(features.index[rows_idx], errors, strict=True):
                    rows.append(
                        {
                            "prov": province,
                            "h": h,
                            "period": period,
                            "model": model,
                            "origin": origin,
                            "abs_pct_err": float(err),
                        }
                    )
            if period == "post":
                level_ratio[f"h{h}"] = float(np.median(forecasts["level_frozen"] / truth))
    return rows, level_ratio


def run(data_dir: Path = DATA_DIR, output_dir: Path = OUTPUT_DIR) -> dict:
    """Run the frozen experiment, write ``frozen_forecasts.csv`` and ``frozen_results.json``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    level_ratios: dict[str, dict[str, float]] = {}
    for province in PROVINCES:
        features = build_features(weekly_series(province, data_dir))
        province_rows, ratios = frozen_forecasts(features, province)
        rows.extend(province_rows)
        level_ratios[province] = ratios

    errors = pd.DataFrame(rows)
    errors.to_csv(output_dir / FORECASTS_FILE, index=False)

    by_period = errors.groupby(["period", "h", "model"]).abs_pct_err.median().unstack().round(1)
    post_h2 = (
        errors[(errors.period == "post") & (errors.h == 2)]
        .groupby(["prov", "model"])
        .abs_pct_err.median()
        .unstack()
        .round(1)
    )
    results = {
        "median_ape": {f"{a}|h{b}": v for (a, b), v in by_period.to_dict("index").items()},
        "post_h2_by_province": post_h2.to_dict("index"),
        "level_model_post_median_forecast_to_actual": level_ratios,
    }
    with open(output_dir / RESULTS_FILE, "w") as fh:
        json.dump(results, fh, indent=1)
    return results
