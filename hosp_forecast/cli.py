"""Command-line entry point: ``python -m hosp_forecast [stage]``.

Stages run in dependency order. ``all`` (the default) runs rolling, frozen and figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import figure, frozen, rolling
from .config import DATA_DIR, OUTPUT_DIR

STAGES = ("all", "rolling", "frozen", "figure")


def _print_rolling(results: dict) -> None:
    print("Rolling models: median absolute % error by period, horizon and model")
    for key, value in results["summary"].items():
        print(f"  {key:<28} median {value['median']:6.2f}   n {int(value['count'])}")
    print("Gain from adding case growth (mean difference in percentage points, 95% CI)")
    for key, value in results["with_cases_minus_occupancy_only"].items():
        lo, hi = value["ci95"]
        print(f"  {key:<8} {value['mean_diff_pctpts']:7.2f}   [{lo:.2f}, {hi:.2f}]")


def _print_frozen(results: dict) -> None:
    print("Frozen models: median absolute % error by period and horizon")
    for key, value in results["median_ape"].items():
        cells = "   ".join(f"{m} {v:5.1f}" for m, v in value.items())
        print(f"  {key:<16} {cells}")
    print("Level model after restriction: median forecast / actual")
    for province, ratios in results["level_model_post_median_forecast_to_actual"].items():
        cells = "   ".join(f"{h} {v:.3f}" for h, v in ratios.items())
        print(f"  {province}  {cells}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hosp_forecast", description=__doc__)
    parser.add_argument("stage", nargs="?", choices=STAGES, default="all")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--quiet", action="store_true", help="do not print summaries")
    args = parser.parse_args(argv)

    results = None
    frozen_results = None
    if args.stage in ("all", "rolling"):
        results = rolling.run(args.data_dir, args.output_dir)
        if not args.quiet:
            _print_rolling(results)
    if args.stage in ("all", "frozen"):
        frozen_results = frozen.run(args.data_dir, args.output_dir)
        if not args.quiet:
            _print_frozen(frozen_results)
    if args.stage in ("all", "figure"):
        path = figure.make_figure(frozen_results, args.data_dir, args.output_dir)
        if not args.quiet:
            print(f"Figure written to {path}")
    if not args.quiet:
        print(f"Outputs in {args.output_dir}")
        if results is not None:
            print("Environment: " + json.dumps(results["environment"]))
    return 0
