"""The pipeline must keep reproducing the published results in ``outputs/``.

This runs the full analysis (a second or two) into a temporary folder and compares every
number against the committed JSON files. The ``environment``
block is skipped because it records library versions rather than results.
"""

import json
import math

import pytest

from hosp_forecast import frozen, rolling
from hosp_forecast.config import OUTPUT_DIR


def _flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from _flatten(value, f"{prefix}/{key}")
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from _flatten(value, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def _assert_same(published: dict, fresh: dict, skip_prefix: str | None = None) -> None:
    published_flat = dict(_flatten(published))
    fresh_flat = dict(_flatten(fresh))
    for key, expected in published_flat.items():
        if skip_prefix and key.startswith(skip_prefix):
            continue
        assert key in fresh_flat, f"{key} missing from fresh results"
        actual = fresh_flat[key]
        if isinstance(expected, float):
            assert math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12), (
                f"{key}: published {expected}, fresh {actual}"
            )
        else:
            assert actual == expected, f"{key}: published {expected}, fresh {actual}"


@pytest.fixture(scope="module")
def fresh_outputs(tmp_path_factory):
    out = tmp_path_factory.mktemp("outputs")
    return {
        "results.json": rolling.run(output_dir=out),
        "frozen_results.json": frozen.run(output_dir=out),
    }


def test_rolling_results_are_reproduced(fresh_outputs):
    with open(OUTPUT_DIR / "results.json") as fh:
        published = json.load(fh)
    _assert_same(published, fresh_outputs["results.json"], skip_prefix="/environment")


def test_frozen_results_are_reproduced(fresh_outputs):
    with open(OUTPUT_DIR / "frozen_results.json") as fh:
        published = json.load(fh)
    _assert_same(published, fresh_outputs["frozen_results.json"])
