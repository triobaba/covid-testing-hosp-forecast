import pandas as pd
import pytest

from hosp_forecast.config import END, PROVINCES, START
from hosp_forecast.data import _require_contiguous_weeks, weekly_series


@pytest.mark.parametrize("province", PROVINCES)
def test_every_province_has_156_contiguous_weeks(province):
    frame = weekly_series(province)
    assert len(frame) == 156
    assert frame.index[0] == START
    assert frame.index[-1] == END
    assert (frame.index.to_series().diff().dropna() == pd.Timedelta(days=7)).all()
    assert (frame.cases > 0).all()
    assert (frame.occ > 0).all()


def test_contiguity_check_rejects_a_gap():
    index = pd.DatetimeIndex(["2021-01-04", "2021-01-11", "2021-01-25"])
    frame = pd.DataFrame({"cases": [1.0, 1.0, 1.0], "occ": [1.0, 1.0, 1.0]}, index=index)
    with pytest.raises(ValueError, match="not contiguous"):
        _require_contiguous_weeks(frame, "XX")
