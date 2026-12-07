"""Drift report and calibration tests on synthetic data: no network, no data/ directory."""

import json
import math

import pandas as pd
import pytest

from src.data.columns import CALENDAR, DEFAULT_FEATURES
from src.data.splits import REPO_ROOT
from src.monitoring import calibrate as cal
from src.monitoring.drift import (
    DEFAULT_ALERT_SHARE,
    DEFAULT_SEVERE_THRESHOLD,
    DEFAULT_THRESHOLD,
    MONITORED,
    drift_report,
)
from src.monitoring.quality import DEFAULT_TOLERANCE
from tests.synthetic import synthetic_design

DISTANCES = {"wasserstein", "jensenshannon"}


@pytest.fixture(scope="module")
def frames():
    df = synthetic_design()
    return df[df["split"] == "train"], df[df["split"] == "val"]


@pytest.fixture(scope="module")
def clean(frames):
    return drift_report(*frames)


def shifted(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Copy with each numeric column moved far out of range and each categorical one replaced."""
    out = df.copy()
    for c in columns:
        out[c] = out[c] + 1000 if pd.api.types.is_numeric_dtype(out[c]) else "zz"
    return out


def test_monitored_columns_are_default_features_without_calendar():
    assert MONITORED == [c for c in DEFAULT_FEATURES if c not in CALENDAR]
    assert not set(MONITORED) & set(CALENDAR)
    assert len(MONITORED) == 15


def test_clean_data_does_not_alert(clean):
    assert set(clean.scores) == set(MONITORED)
    assert not clean.alert
    assert clean.share_drifted < DEFAULT_ALERT_SHARE
    assert clean.reference_rows == 300 and clean.current_rows == 100


def test_drifted_columns_and_share_follow_the_scores(clean):
    expected = {c for c, s in clean.scores.items() if s >= clean.threshold}
    assert set(clean.drifted_columns) == expected
    assert clean.share_drifted == len(expected) / len(MONITORED)


def test_shifted_columns_drift_and_raise_the_alert(frames):
    ref, cur = frames
    moved = ["lead_time", "adr", "adults", "children", "meal", "market_segment"]
    result = drift_report(ref, shifted(cur, moved))
    assert set(moved) <= set(result.drifted_columns)
    assert result.alert
    scores = [result.scores[c] for c in result.drifted_columns]
    assert scores == sorted(scores, reverse=True)


def test_a_few_drifted_columns_stay_below_the_alert_share(frames):
    ref, cur = frames
    result = drift_report(ref, shifted(cur, ["lead_time", "adr"]))
    assert {"lead_time", "adr"} <= set(result.drifted_columns)
    assert not result.share_alert


def test_one_severely_drifted_column_alerts_on_its_own(frames):
    ref, cur = frames
    result = drift_report(ref, shifted(cur, ["adr"]))
    assert result.scores["adr"] >= DEFAULT_SEVERE_THRESHOLD
    assert result.severe_columns == ["adr"]
    assert not result.share_alert and result.alert


def test_severe_rule_can_be_turned_off(frames):
    ref, cur = frames
    result = drift_report(ref, shifted(cur, ["adr"]), severe_threshold=math.inf)
    assert result.severe_columns == [] and not result.alert


def test_severe_columns_are_drifted_columns_above_the_severe_level(frames):
    ref, cur = frames
    result = drift_report(ref, shifted(cur, ["lead_time", "adr"]), severe_threshold=0.5)
    assert set(result.severe_columns) == {c for c, s in result.scores.items() if s >= 0.5}
    assert set(result.severe_columns) <= set(result.drifted_columns)


def test_threshold_is_a_parameter(frames):
    ref, cur = frames
    loose, strict = drift_report(ref, cur, threshold=0.05), drift_report(ref, cur, threshold=0.5)
    assert set(strict.drifted_columns) <= set(loose.drifted_columns)
    assert len(loose.drifted_columns) > len(strict.drifted_columns)
    assert loose.scores == pytest.approx(strict.scores)
    assert (loose.threshold, strict.threshold) == (0.05, 0.5)


def test_alert_share_is_a_parameter(frames):
    ref, cur = frames
    cur = shifted(cur, ["lead_time", "adr"])  # 2 of 15 columns drift
    assert drift_report(ref, cur, alert_share=0.1).share_alert
    assert not drift_report(ref, cur, alert_share=0.5).share_alert


def test_calendar_columns_are_ignored(frames, clean):
    ref, cur = frames
    cur = cur.assign(arrival_date_month="December", arrival_date_week_number=52)
    assert drift_report(ref, cur).scores == pytest.approx(clean.scores)


def test_methods_are_distances_even_for_small_windows(frames):
    # Left to its defaults, Evidently would switch to p-value tests below 1,000 rows.
    ref, cur = frames
    result = drift_report(ref, cur.head(20))
    assert set(result.methods.values()) <= DISTANCES
    assert result.methods["lead_time"] == "wasserstein"
    assert result.methods["hotel"] == "jensenshannon"


def test_to_dict_is_json_ready(clean):
    summary = json.loads(json.dumps(clean.to_dict()))
    assert summary["alert"] is False
    assert summary["columns"] == 15
    assert summary["drifted"] == len(summary["drifted_columns"])
    assert summary["severe_columns"] == [] and summary["share_alert"] is False


def test_rejects_bad_input(frames):
    ref, cur = frames
    with pytest.raises(ValueError, match="missing columns"):
        drift_report(ref, cur.drop(columns="lead_time"))
    with pytest.raises(ValueError, match="no rows"):
        drift_report(ref, cur.iloc[:0])
    with pytest.raises(ValueError, match="threshold"):
        drift_report(ref, cur, threshold=0)
    with pytest.raises(ValueError, match="alert_share"):
        drift_report(ref, cur, alert_share=1.5)
    with pytest.raises(ValueError, match="severe_threshold"):
        drift_report(ref, cur, threshold=0.3, severe_threshold=0.2)


# --------------------------------------------------------------------------- calibration
def test_alert_rule_keeps_clean_data_silent_with_headroom():
    rule = cal.alert_rule(max_clean_drifted=3, n_columns=15)
    assert rule == {"alert_count": 5, "alert_share": 0.33, "eligible": True}
    assert 4 / 15 < rule["alert_share"] <= 5 / 15  # 4 columns stay silent, 5 alert
    assert not cal.alert_rule(max_clean_drifted=6, n_columns=15)["eligible"]


def test_select_takes_the_smallest_eligible_threshold():
    rows = {
        "0.1": {"eligible": False, "alert_share": 0.8},
        "0.2": {"eligible": True, "alert_share": 0.33},
        "0.3": {"eligible": True, "alert_share": 0.26},
    }
    assert cal.select(rows) == {"threshold": 0.2, "alert_share": 0.33}
    with pytest.raises(RuntimeError):
        cal.select({"0.1": {"eligible": False, "alert_share": 0.8}})


def test_severe_level_is_the_clean_maximum_with_margin_rounded_up():
    assert cal.severe_level(0.4946) == 0.75  # 0.7419 rounded up
    assert cal.severe_level(0.5) == 0.75  # exact values stay put
    assert cal.severe_level(0.5) > 0.5


def test_tolerance_is_the_clean_maximum_with_margin_and_a_floor():
    assert cal.tolerance_level(0.000201) == 0.002  # 0.001005 rounded up to 0.1%
    assert cal.tolerance_level(0.0) == cal.MIN_TOLERANCE
    assert cal.tolerance_level(0.0002) == 0.001


def with_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Give the synthetic rows arrival dates (validation rows, 300 to 399, span two months)."""
    days = pd.to_timedelta([i % 50 for i in range(len(df))], unit="D")  # Jan 1 to Feb 19
    return df.assign(arrival_date=pd.Timestamp("2017-01-01") + days)


def test_calibration_on_clean_synthetic_data(monkeypatch):
    monkeypatch.setattr(cal, "THRESHOLDS", (0.2, 0.3))
    monkeypatch.setattr(cal, "N_SAMPLES", 2)
    monkeypatch.setattr(cal, "SAMPLE_ROWS", 60)
    out = cal.calibrate(with_dates(synthetic_design()))
    assert set(out["windows"]) == {
        "validation", "month 2017-01", "month 2017-02", "sample 0", "sample 1"
    }
    selected = out["selected"]
    assert selected["clean_windows_alerting"] == []
    assert str(selected["threshold"]) in out["by_threshold"]
    assert selected["severe_threshold"] > out["max_clean_score"]["overall"]
    assert selected["tolerance"] >= cal.MIN_TOLERANCE
    json.dumps(out)


def test_calibration_refuses_holdout_rows():
    df = with_dates(synthetic_design())
    df.loc[df.index[-5:], "split"] = "test"
    with pytest.raises(ValueError, match="train and validation only"):
        cal.calibrate(df)


def test_committed_calibration_matches_the_defaults():
    saved = json.loads((REPO_ROOT / "docs" / "drift_calibration.json").read_text())
    assert saved["selected"]["threshold"] == DEFAULT_THRESHOLD
    assert saved["selected"]["alert_share"] == DEFAULT_ALERT_SHARE
    assert saved["selected"]["severe_threshold"] == DEFAULT_SEVERE_THRESHOLD
    assert saved["selected"]["tolerance"] == DEFAULT_TOLERANCE
    assert saved["selected"]["clean_windows_alerting"] == []
    assert saved["monitored_columns"] == MONITORED
