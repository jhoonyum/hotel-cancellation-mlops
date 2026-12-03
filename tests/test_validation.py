"""Data checks before training (src/data/validation.py), on synthetic data."""

import numpy as np
import pytest

from src.data.columns import TARGET
from src.data.validation import check_schema, quality_counts
from tests.synthetic import synthetic_design


def test_clean_data_passes_the_schema_check():
    check_schema(synthetic_design())


@pytest.mark.parametrize(
    "corrupt, message",
    [
        pytest.param(lambda d: d.drop(columns="adr"), "missing columns: \\['adr'\\]", id="missing"),
        pytest.param(lambda d: d.assign(adr=d["adr"].astype(str)), "adr", id="numeric as text"),
        pytest.param(lambda d: d.assign(**{TARGET: 2}), "other than 0 and 1", id="target not 0/1"),
        pytest.param(
            lambda d: d.assign(**{TARGET: np.nan}), "missing values", id="target missing"
        ),
    ],
)
def test_schema_problems_stop_with_a_clear_message(corrupt, message):
    with pytest.raises(ValueError, match=message):
        check_schema(corrupt(synthetic_design()))


def test_quality_counts_find_each_planted_problem():
    d = synthetic_design().assign(meal="BB", market_segment="Direct", distribution_channel="TA/TO")
    d[["adults", "babies", "stays_in_weekend_nights", "stays_in_week_nights"]] = 1
    d["children"] = d["children"].astype(float)
    d["adr"] = 100.0
    d.loc[0, "adr"] = -6.38
    d.loc[1:2, "adr"] = 0.0
    d.loc[3, "adr"] = 5400.0
    d.loc[4, ["adults", "children", "babies"]] = 0
    d.loc[5, ["stays_in_weekend_nights", "stays_in_week_nights"]] = 0
    d.loc[6, "children"] = np.nan
    d.loc[7, "meal"] = "Undefined"
    d.loc[8, "market_segment"] = "Undefined"
    d.loc[9, "distribution_channel"] = "Undefined"
    d.loc[len(d)] = d.loc[10]  # one exact copy of another row

    counts = quality_counts(d)

    assert counts == {
        "rows": 401,
        "duplicate_rows": 1,
        "adr_negative": 1,
        "adr_zero": 2,
        "adr_at_least_1000": 1,
        "no_guests": 1,
        "zero_nights": 1,
        "children_missing": 1,
        "meal_undefined": 1,
        "market_segment_undefined": 1,
        "distribution_channel_undefined": 1,
    }


def test_duplicates_ignore_the_columns_added_by_the_split():
    d = synthetic_design()
    d.loc[len(d)] = d.loc[0]
    d.loc[len(d) - 1, "split"] = "val"  # same booking, different split label
    assert quality_counts(d)["duplicate_rows"] == 1
