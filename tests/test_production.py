"""Production check through the API: TestClient, synthetic data, a throwaway registry.

No server, no network, no data/ directory; the test split is never read.
"""

import json
from json import dumps

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data.columns import DEFAULT_FEATURES
from src.monitoring import corruptions as cx
from src.monitoring import production as prod
from src.monitoring.quality import build_profile
from src.serving.app import create_app
from src.training.registry import promote_if_better
from tests.synthetic import synthetic_design

NAME = "t-production"


@pytest.fixture(scope="module")
def client(tracked):
    uri, results = tracked
    promote_if_better(results["hgb_default"], uri, name=NAME)
    with TestClient(create_app(uri, NAME)) as c:
        yield c


@pytest.fixture(scope="module")
def frames():
    df = synthetic_design()
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"][DEFAULT_FEATURES].reset_index(drop=True)
    return train, val, build_profile(train)


class LoggingClient:
    """Wraps the test client and appends PR #10-style log lines for every scored booking."""

    def __init__(self, inner, path):
        self.inner, self.path = inner, path

    def post(self, url, json=None):  # `json` as in httpx; the module is used as dumps() below
        response = self.inner.post(url, json=json)
        if response.status_code == 200:
            scored = zip(json["bookings"], response.json()["predictions"], strict=True)
            with self.path.open("a") as f:
                for booking, p in scored:
                    f.write(dumps({"ts": "t", "semver": "1.0.0", **p, "booking": booking}) + "\n")
        return response


# --------------------------------------------------------------------------- helpers
def test_payload_is_plain_json_with_none_for_missing():
    df = pd.DataFrame({"children": [np.nan, 2.0], "adults": np.array([1, 2], dtype=np.int64)})
    rows = prod.to_payload(df)
    assert rows == [{"children": None, "adults": 1}, {"children": 2.0, "adults": 2}]
    assert type(rows[0]["adults"]) is int
    json.dumps(rows)


def test_rejected_rows_reads_the_422_detail():
    detail = [
        {"loc": ["body", "bookings", 3, "adults"], "msg": "x"},
        {"loc": ["body", "bookings", 3, "lead_time"], "msg": "x"},
        {"loc": ["body", "bookings", 7, "adr"], "msg": "x"},
        {"loc": ["body"], "msg": "not about a row"},
    ]
    assert prod.rejected_rows(detail) == {3: "adults", 7: "adr"}
    assert prod.rejected_rows("garbage") == {}


def test_prediction_log_is_read_from_an_offset(tmp_path):
    log = tmp_path / "predictions.jsonl"
    line = {"ts": "t", "semver": "1.0.0", "probability": 0.4, "label": 0, "booking": {"adr": 1.0}}
    log.write_text(json.dumps(line) + "\n")
    offset = prod.log_size(log)
    with log.open("a") as f:
        f.write(json.dumps(line | {"booking": {"adr": 2.0}}) + "\n")
    rows = prod.read_prediction_log(log, offset)
    assert rows["adr"].tolist() == [2.0]
    assert prod.read_prediction_log(log, 0, offset)["adr"].tolist() == [1.0]  # up to `end`
    assert rows["log_semver"].tolist() == ["1.0.0"]


def test_holdout_needs_explicit_confirmation(tmp_path):
    with pytest.raises(PermissionError, match="confirm"):
        prod.load_holdout()
    pd.DataFrame({"arrival_date": ["2017-04-01"], "adr": [90.0]}).to_csv(tmp_path / "test.csv")
    assert len(prod.load_holdout(confirm=True, holdout_dir=tmp_path)) == 1


# --------------------------------------------------------------------------- through the API
def adults_negated(val: pd.DataFrame, fraction: float) -> pd.DataFrame:
    """Negative adults on `fraction` of rows; adults made positive first (-0 would stay valid)."""
    return cx.negate(val.assign(adults=val["adults"] + 1), "adults", fraction)


def test_clean_batch_is_scored_and_silent(client, frames):
    train, val, profile = frames
    out = prod.check_one(client, train, val, profile)
    assert out["api"]["rejected"] == 0 and out["api"]["accepted"] == len(val)
    assert out["monitored_rows"] == len(val) and out["monitored_from"] == "accepted rows"
    assert not out["alert"] and out["layers"] == []


def test_send_works_in_chunks(client, frames):
    sent = prod.send(client, frames[1], chunk=30)
    assert (sent.sent, len(sent.accepted), len(sent.predictions)) == (100, 100, 100)
    assert sent.semver is not None


def test_schema_rejections_are_counted_by_field(client, frames):
    train, val, profile = frames
    out = prod.check_one(client, train, adults_negated(val, 0.1), profile)
    assert out["api"]["rejected"] == 10 and out["api"]["rejected_fields"] == {"adults": 10}
    assert out["monitored_rows"] == 90
    assert "api_rejected" in out["layers"]


def test_a_dropped_column_never_reaches_the_model(client, frames):
    train, val, profile = frames
    out = prod.check_one(client, train, cx.drop(val, "adr"), profile)
    assert out["api"]["rejected"] == len(val) and out["monitored_rows"] == 0
    assert out["monitor"] is None and out["layers"] == ["api_rejected"]


def test_accepted_corruptions_reach_the_monitor(client, frames):
    train, val, profile = frames
    out = prod.check_one(client, train, cx.scale(val, "adr", 100), profile)
    assert out["api"]["rejected"] == 0
    assert {"quality", "drift_severe"} <= set(out["layers"])


def test_monitor_reads_the_prediction_log_when_given(client, frames, tmp_path):
    train, val, profile = frames
    log = tmp_path / "predictions.jsonl"
    logging_client = LoggingClient(client, log)
    first = prod.check_one(logging_client, train, val, profile, log_path=log)
    second = prod.check_one(logging_client, train, adults_negated(val, 0.1), profile, log)
    assert first["monitored_from"] == "prediction log" and first["log_matches_api"]
    assert second["monitored_rows"] == 90 and second["log_matches_api"]  # only this run's lines
    # Each batch's byte range in the log reads back exactly its own lines, in order.
    assert first["log_bytes"][1] == second["log_bytes"][0]
    for result in (first, second):
        rows = prod.read_prediction_log(log, *result["log_bytes"])
        assert len(rows) == result["monitored_rows"]
    assert prod.read_prediction_log(log, *first["log_bytes"])["adr"].tolist() == val["adr"].tolist()


def test_production_check_runs_the_control_and_the_scenarios(client, frames):
    train, val, _ = frames
    names = ["adr in cents (x100), all rows", "adr column dropped"]
    results = prod.production_check(client, train, val, scenarios=names)
    assert list(results) == [prod.CLEAN, *names]
    assert not results[prod.CLEAN]["alert"]
    assert all(results[n]["alert"] for n in names)
    json.dumps(results)


def test_served_model_records_the_run_id_and_matches_health(tracked, client):
    uri, results = tracked
    health = client.get("/health").json()
    model = prod.served_model(uri, health, NAME)
    assert model["version"] == health["version"] and model["semver"] == health["semver"]
    assert model["threshold"] == health["threshold"]
    assert model["run_id"] == results["hgb_default"]["run_id"]
    json.dumps(model)


def test_served_model_refuses_a_stale_api(tracked, client):
    uri, _ = tracked
    stale = {**client.get("/health").json(), "version": "999"}
    with pytest.raises(ValueError, match="restart the API"):
        prod.served_model(uri, stale, NAME)
    with pytest.raises(LookupError):
        prod.served_model(uri, stale, "t-no-such-model")


class DroppingClient(LoggingClient):
    """Scores every booking but loses the log lines, as #10 does when a write fails."""

    def post(self, url, json=None):
        return self.inner.post(url, json=json)


def test_a_log_that_misses_scored_rows_stops_the_check(client, frames, tmp_path):
    train, val, profile = frames
    log = tmp_path / "predictions.jsonl"
    log.touch()
    with pytest.raises(RuntimeError, match="prediction_log_errors_total"):
        prod.check_one(DroppingClient(client, log), train, val, profile, log_path=log)
