"""Test-split performance from the prediction log: synthetic data, no data/ directory.

The test split is never read; a synthetic frame stands in for it.
"""

import json

import numpy as np
import pytest

from src.data.columns import DEFAULT_FEATURES, TARGET
from src.monitoring.performance import align, performance
from src.monitoring.production import read_prediction_log, to_payload
from src.training.evaluate import summary
from tests.synthetic import synthetic_design

THRESHOLD = 0.6


@pytest.fixture
def test_split():
    df = synthetic_design(n=200, seed=1).drop(columns="split").reset_index(drop=True)
    df.loc[[2, 5], "children"] = np.nan  # missing children are logged as null
    return df


def write_log(path, rows, probabilities, threshold=THRESHOLD):
    """PR #10's format: one line per scored booking, the booking as the API accepted it."""
    with path.open("w") as f:
        for booking, p in zip(to_payload(rows[DEFAULT_FEATURES]), probabilities, strict=True):
            line = {"ts": "t", "endpoint": "/predict_batch", "semver": "1.1.0",
                    "probability": float(p), "label": int(p >= threshold), "booking": booking}
            f.write(json.dumps(line) + "\n")
    return read_prediction_log(path)


def test_metrics_equal_the_validation_code_on_the_same_rows(test_split, tmp_path):
    p = np.random.default_rng(0).uniform(size=len(test_split))
    logged = write_log(tmp_path / "log.jsonl", test_split, p)
    result = performance(test_split, logged, THRESHOLD)
    expected = summary(test_split[TARGET].to_numpy(), p >= THRESHOLD, 2.0)
    assert result["rows"] == {"test": 200, "scored": 200, "rejected": 0}
    for name in ("cost_per_1000", "precision", "recall", "flagged_share", "tp", "fp", "fn", "tn"):
        assert result[name] == expected[name]


def test_rows_the_api_rejected_are_skipped_and_counted(test_split, tmp_path):
    kept = test_split.drop(index=[3, 7, 150])
    p = np.full(len(kept), 0.9)
    logged = write_log(tmp_path / "log.jsonl", kept, p)
    assert align(test_split, logged) == list(kept.index)
    assert performance(test_split, logged, THRESHOLD)["rows"]["rejected"] == 3


def test_a_log_that_is_not_this_test_set_stops(test_split, tmp_path):
    other = test_split.copy()
    other.loc[10, "adr"] += 1.0  # one booking differs from the test row
    logged = write_log(tmp_path / "log.jsonl", other, np.full(len(other), 0.5))
    with pytest.raises(ValueError, match="does not match"):
        performance(test_split, logged, THRESHOLD)


def test_labels_must_come_from_the_stored_threshold(test_split, tmp_path):
    p = np.random.default_rng(0).uniform(size=len(test_split))
    logged = write_log(tmp_path / "log.jsonl", test_split, p, threshold=0.5)
    with pytest.raises(ValueError, match="not probability >= 0.6"):
        performance(test_split, logged, THRESHOLD)
