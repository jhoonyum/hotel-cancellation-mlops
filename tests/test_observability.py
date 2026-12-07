"""Monitoring hooks of the API: the prediction log and the Prometheus metrics.

Each test gets a fresh app (fresh counters) and its own log file in a temporary folder.
"""

import json

import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from src.serving.app import create_app
from src.training.registry import promote_if_better
from tests.synthetic import synthetic_bookings

NAME = "t-obs"


@pytest.fixture(scope="module")
def uri(tracked):
    uri, results = tracked
    promote_if_better(results["hgb_default"], uri, name=NAME)
    return uri


@pytest.fixture
def served(uri, tmp_path):
    """(test client, path of its prediction log)."""
    log = tmp_path / "predictions.jsonl"
    with TestClient(create_app(uri, NAME, prediction_log=log)) as client:
        yield client, log


def metric(client, name, **labels) -> float:
    """Value of one metric sample from /metrics, 0 if it has not been recorded yet."""
    for family in text_string_to_metric_families(client.get("/metrics").text):
        for s in family.samples:
            if s.name == name and all(s.labels.get(k) == v for k, v in labels.items()):
                return s.value
    return 0.0


def test_every_scored_booking_is_logged(served):
    client, log = served
    bookings = synthetic_bookings(5)
    client.post("/predict", json=bookings[0])
    client.post("/predict_batch", json={"bookings": bookings})
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(lines) == 6
    assert lines[0]["booking"] == bookings[0]
    assert lines[0]["endpoint"] == "/predict"
    assert lines[1]["endpoint"] == "/predict_batch"
    assert {"ts", "semver", "probability", "label"} <= set(lines[0])


def test_rejected_requests_are_counted_and_not_logged(served):
    client, log = served
    bad = {**synthetic_bookings(1)[0], "adults": -1}
    assert client.post("/predict", json=bad).status_code == 422
    assert metric(client, "api_rejected_requests_total", endpoint="/predict") == 1
    assert metric(client, "api_requests_total", endpoint="/predict", status="422") == 1
    assert log.read_text() == ""  # nothing was scored


def test_unseen_category_is_counted(served):
    client, _ = served
    booking = {**synthetic_bookings(1)[0], "market_segment": "Space tourism"}
    assert client.post("/predict", json=booking).status_code == 200
    assert metric(client, "unseen_category_total", column="market_segment") == 1
    assert metric(client, "unseen_category_total", column="hotel") == 0


def test_predictions_are_counted_by_label(served):
    client, _ = served
    client.post("/predict_batch", json={"bookings": synthetic_bookings(10)})
    total = sum(metric(client, "predictions_total", label=x) for x in ("0", "1"))
    assert total == 10


def test_metrics_endpoint_is_plain_prometheus_text(served):
    client, _ = served
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "api_requests_total" in response.text

def test_a_failed_log_write_does_not_fail_the_prediction(served):
    """The log path turns into a folder after startup, so every write raises an OSError."""
    client, log = served
    log.unlink()
    log.mkdir()
    response = client.post("/predict_batch", json={"bookings": synthetic_bookings(3)})
    assert response.status_code == 200
    assert metric(client, "prediction_log_errors_total") == 3
    total = sum(metric(client, "predictions_total", label=x) for x in ("0", "1"))
    assert total == 3  # counted once the write was handled, even though it failed


def test_refuses_to_start_when_the_log_cannot_be_written(uri, tmp_path):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("")
    app = create_app(uri, NAME, prediction_log=blocker / "predictions.jsonl")
    with pytest.raises(RuntimeError, match="chmod 777 logs"), TestClient(app):
        pass


def test_building_the_app_creates_no_log_folder(uri, tmp_path):
    """Importing src.serving.app builds an app; that alone must not create logs/."""
    log = tmp_path / "logs" / "predictions.jsonl"
    create_app(uri, NAME, prediction_log=log)
    assert not log.parent.exists()


def test_labeled_series_start_at_zero_before_any_request(served):
    """A series that first appears mid-burst hides that burst from rate(); see start_series."""
    client, _ = served
    text = client.get("/metrics").text
    for line in (
        'api_rejected_requests_total{endpoint="/predict"} 0.0',
        'api_rejected_requests_total{endpoint="/predict_batch"} 0.0',
        'unseen_category_total{column="hotel"} 0.0',
        'unseen_category_total{column="meal"} 0.0',
        'api_requests_total{endpoint="/predict",status="500"} 0.0',
        'api_requests_total{endpoint="/predict_batch",status="500"} 0.0',
    ):
        assert line in text, line
    assert 'predictions_total{label="1",semver=' in text
