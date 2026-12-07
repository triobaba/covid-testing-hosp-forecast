"""Two-panel figure: one province's weekly series, and post-restriction errors by province."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from .config import DATA_DIR, FIGURE_PROVINCE, FIRST_RESTRICTION, OUTPUT_DIR  # noqa: E402
from .data import weekly_series  # noqa: E402
from .frozen import RESULTS_FILE as FROZEN_RESULTS_FILE  # noqa: E402

FIGURE_FILE = "figure.png"

MODELS = [
    ("growth_frozen", "#2c6fb5", "Case-growth model"),
    ("persistence", "#999999", "Persistence"),
    ("level_frozen", "#b5442c", "Case-level model"),
]


def make_figure(
    frozen_results: dict | None = None,
    data_dir: Path = DATA_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """Draw ``figure.png`` into ``output_dir`` and return its path.

    ``frozen_results`` is the dict returned by ``frozen.run``; if omitted it is read from the
    output directory.
    """
    if frozen_results is None:
        with open(output_dir / FROZEN_RESULTS_FILE) as fh:
            frozen_results = json.load(fh)

    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4))

    series = weekly_series(FIGURE_PROVINCE, data_dir)
    restriction = FIRST_RESTRICTION[FIGURE_PROVINCE]
    left.plot(series.index, series.cases, color="#444444", lw=1.2, label="Weekly reported cases")
    left.plot(
        series.index, series.occ * 10, color="#b5442c", lw=1.2, label="Hospital occupancy (x10)"
    )
    left.axvline(restriction, ls="--", color="k", lw=0.8)
    left.set_yscale("log")
    left.xaxis.set_major_locator(mdates.YearLocator())
    left.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    left.set_ylim(150, 2e5)
    left.text(
        restriction - pd.Timedelta(days=12),
        190,
        "Ontario restricts PCR testing",
        fontsize=8,
        ha="right",
    )
    left.set_title("A. Ontario: cases and occupancy, weekly", loc="left", fontsize=9)
    left.legend(fontsize=7, frameon=False, loc="upper left")

    by_province = frozen_results["post_h2_by_province"]
    provinces = list(by_province)
    x = np.arange(len(provinces))
    width = 0.27
    for i, (model, colour, label) in enumerate(MODELS):
        right.bar(
            x + (i - 1) * width,
            [by_province[p][model] for p in provinces],
            width,
            color=colour,
            label=label,
        )
    right.set_xticks(x, provinces)
    right.set_ylabel("Median abs. % error")
    right.legend(fontsize=7, frameon=False)
    right.set_title(
        "B. 2-week forecasts after restriction, models fitted before", loc="left", fontsize=9
    )

    for axis in (left, right):
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / FIGURE_FILE
    plt.savefig(path, dpi=200)
    plt.close(fig)
    return path
