"""Quality checks, corruptions, the combined monitor and the stress-test dry run.

Synthetic data only: no network, no data/ directory (the last test reads the committed results).
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.data.splits import REPO_ROOT
from src.monitoring import corruptions as cx
from src.monitoring import simulate
from src.monitoring.drift import MONITORED
from src.monitoring.monitor import check_batch
from src.monitoring.quality import build_profile, quality_check
from tests.synthetic import synthetic_design


@pytest.fixture(scope="module")
def frames():
    df = synthetic_design()
    return df[df["split"] == "train"], df[df["split"] == "val"]


@pytest.fixture(scope="module")
def profile(frames):
    return build_profile(frames[0])


def checks(result) -> set[tuple[str, str]]:
    return {(i.column, i.check) for i in result.issues}


# --------------------------------------------------------------------------- quality
def test_profile_covers_every_monitored_column(profile):
    assert set(profile.ranges) | set(profile.categories) == set(MONITORED)
    assert not set(profile.ranges) & set(profile.categories)
    json.dumps(profile.to_dict())


def test_clean_batch_passes(frames, profile):
    result = quality_check(frames[1], profile)
    assert not result.alert and result.issues == []
    assert result.blocking_columns == []


def test_out_of_range_values_are_flagged(frames, profile):
    result = quality_check(cx.scale(frames[1], "adr", 100), profile)
    assert ("adr", "out_of_range") in checks(result)
    assert result.blocking_columns == []


def test_tolerance_lets_a_few_bad_rows_through(frames, profile):
    one_bad = cx.negate(frames[1], "adults", fraction=0.01)  # 1 row of 100
    assert not quality_check(one_bad, profile, tolerance=0.02).alert
    assert quality_check(one_bad, profile, tolerance=0.002).alert


def test_unseen_categories_are_flagged(frames, profile):
    result = quality_check(cx.relabel(frames[1], "meal", "XX", 0.1), profile)
    issue = next(i for i in result.issues if i.check == "unseen_category")
    assert issue.column == "meal" and issue.share == pytest.approx(0.1)
    assert "'XX'" in issue.detail


def test_missing_and_mistyped_columns_block_drift(frames, profile):
    assert quality_check(cx.drop(frames[1], "adr"), profile).blocking_columns == ["adr"]
    text = quality_check(cx.as_text(frames[1], "lead_time", " days"), profile)
    assert ("lead_time", "wrong_type") in checks(text)
    assert text.blocking_columns == ["lead_time"]


def test_missing_values_compare_with_the_reference_rate(frames):
    ref, cur = frames
    profile = build_profile(cx.blank(ref, "lead_time", 0.2))  # reference already 20% missing
    same = quality_check(cx.blank(cur, "lead_time", 0.2), profile)
    more = quality_check(cx.blank(cur, "lead_time", 0.6), profile)
    assert ("lead_time", "missing_values") not in checks(same)
    assert ("lead_time", "missing_values") in checks(more)


def test_an_all_missing_column_blocks_drift(frames, profile):
    result = quality_check(cx.blank(frames[1], "customer_type"), profile)
    assert result.blocking_columns == ["customer_type"]


def test_quality_rejects_bad_input(frames, profile):
    with pytest.raises(ValueError, match="no rows"):
        quality_check(frames[1].iloc[:0], profile)
    with pytest.raises(ValueError, match="tolerance"):
        quality_check(frames[1], profile, tolerance=1.0)


# --------------------------------------------------------------------------- corruptions
def test_corruptions_leave_the_input_unchanged(frames):
    cur = frames[1]
    before = cur.copy()
    for scenario in cx.SCENARIOS.values():
        scenario.apply(cur)
    pd.testing.assert_frame_equal(cur, before)


def test_fraction_corrupts_that_share_of_rows(frames):
    cur = frames[1]
    out = cx.scale(cur, "adr", 100, fraction=0.2, seed=3)
    assert (out["adr"] != cur["adr"]).sum() == 20
    pd.testing.assert_frame_equal(out, cx.scale(cur, "adr", 100, fraction=0.2, seed=3))
    with pytest.raises(ValueError, match="fraction"):
        cx.scale(cur, "adr", 100, fraction=0)


def test_swap_exchanges_values(frames):
    cur = frames[1]
    out = cx.swap(cur, "lead_time", "adr")
    np.testing.assert_array_equal(out["lead_time"], cur["adr"])
    np.testing.assert_array_equal(out["adr"], cur["lead_time"])


def test_scenarios_cover_the_syllabus_categories():
    kinds = {s.kind for s in cx.SCENARIOS.values()}
    assert {"out of bounds", "swapped columns", "schema change"} <= kinds


# --------------------------------------------------------------------------- monitor
def test_monitor_is_silent_on_clean_data(frames):
    result = check_batch(*frames)
    assert not result.alert and result.layers == []
    assert result.drift is not None


def test_monitor_skips_drift_when_the_schema_is_broken(frames):
    ref, cur = frames
    result = check_batch(ref, cx.drop(cur, "adr"))  # drift_report alone would raise
    assert result.drift_skipped and result.alert
    assert result.layers == ["quality"]
    json.dumps(result.to_dict())


def test_monitor_reports_every_rule_that_fires(frames):
    ref, cur = frames
    result = check_batch(ref, cx.scale(cur, "adr", 100))
    assert result.layers == ["quality", "drift_severe"]


# --------------------------------------------------------------------------- dry run
def test_dry_run_on_synthetic_data():
    results = simulate.run(synthetic_design())
    assert list(results) == [simulate.CONTROL, *cx.SCENARIOS]
    assert not results[simulate.CONTROL]["alert"]
    assert results["adr column dropped"]["drift_skipped"]
    assert results["adr in cents (x100), all rows"]["alert"]
    json.dumps(results)


def test_dry_run_refuses_holdout_rows():
    df = synthetic_design()
    df.loc[df.index[-5:], "split"] = "test"
    with pytest.raises(ValueError, match="train and validation only"):
        simulate.run(df)


def test_committed_results_catch_every_scenario_and_spare_the_control():
    saved = json.loads((REPO_ROOT / "docs" / "stress_test_results.json").read_text())
    assert set(saved) == {simulate.CONTROL, *cx.SCENARIOS}
    assert not saved[simulate.CONTROL]["alert"]
    assert all(saved[name]["alert"] for name in cx.SCENARIOS)
