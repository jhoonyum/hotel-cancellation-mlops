"""API tests with FastAPI's TestClient: no server, no Docker, no network, no data/ directory.

The champion is the synthetic `hgb_default` run from the shared `tracked` store
(tests/conftest.py), registered under a test-only model name.
"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data.columns import DEFAULT_FEATURES
from src.serving.app import create_app
from src.serving.schemas import MAX_BATCH, Booking
from src.training.registry import load_champion, promote_if_better
from tests.synthetic import synthetic_bookings

NAME = "t-api"


@pytest.fixture(scope="module")
def served(tracked):
    """(test client, the champion loaded directly from the registry)."""
    uri, results = tracked
    promote_if_better(results["hgb_default"], uri, name=NAME)
    with TestClient(create_app(uri, NAME)) as client:
        yield client, load_champion(uri, name=NAME)


def test_booking_schema_is_exactly_the_model_input():
    assert set(Booking.model_fields) == set(DEFAULT_FEATURES)


def test_health_reports_the_served_model(served):
    client, champion = served
    body = client.get("/health").json()
    assert body == {
        "status": "ok",
        "model": NAME,
        "threshold": champion.threshold,
        "version": "1",
        "semver": "1.0.0",
    }


def test_predict_gives_the_same_probability_as_the_model_itself(served):
    """No training-serving skew: the API adds nothing between the request and the model."""
    client, champion = served
    bookings = synthetic_bookings(20)
    direct = champion.model.predict_proba(pd.DataFrame(bookings)[champion.features])[:, 1]
    for booking, p in zip(bookings, direct, strict=True):
        body = client.post("/predict", json=booking).json()
        assert body["probability"] == pytest.approx(p, abs=1e-12)
        assert body["label"] == int(p >= champion.threshold)
        assert (body["version"], body["semver"]) == ("1", "1.0.0")


def test_predict_batch_matches_predict_in_request_order(served):
    client, _ = served
    bookings = synthetic_bookings(20)
    batch = client.post("/predict_batch", json={"bookings": bookings}).json()
    single = [client.post("/predict", json=b).json()["probability"] for b in bookings]
    assert [p["probability"] for p in batch["predictions"]] == pytest.approx(single, abs=1e-12)


def changed(**fields) -> dict:
    return {**synthetic_bookings(1)[0], **fields}


def without(field: str) -> dict:
    booking = synthetic_bookings(1)[0]
    del booking[field]
    return booking


@pytest.mark.parametrize(
    "booking",
    [
        pytest.param(without("adults"), id="missing field"),
        pytest.param(changed(childern=1), id="unknown field (typo)"),
        pytest.param(changed(lead_time="soon"), id="wrong type"),
        pytest.param(changed(adults=-1), id="negative count"),
        pytest.param(changed(adults=1.5), id="fractional count"),
        pytest.param(changed(arrival_date_week_number=54), id="week out of range"),
        pytest.param(changed(arrival_date_day_of_month=0), id="day out of range"),
        pytest.param(changed(is_repeated_guest=2), id="flag not 0/1"),
        pytest.param(changed(arrival_date_month="Smarch"), id="unknown month"),
        pytest.param(changed(market_segment=""), id="empty category"),
    ],
)
def test_rejects_impossible_bookings(served, booking):
    client, _ = served
    assert client.post("/predict", json=booking).status_code == 422


@pytest.mark.parametrize(
    "booking",
    [
        pytest.param(changed(adr=-6.38), id="negative price (occurs in real data)"),
        pytest.param(changed(lead_time=5000), id="extreme lead time"),
        pytest.param(changed(market_segment="Space tourism"), id="category never seen"),
        pytest.param(changed(children=None), id="missing children"),
        pytest.param(without("children"), id="children omitted"),
        pytest.param(changed(adults=2.0), id="whole-number float"),
    ],
)
def test_scores_unusual_but_valid_bookings(served, booking):
    client, _ = served
    response = client.post("/predict", json=booking)
    assert response.status_code == 200
    assert 0.0 <= response.json()["probability"] <= 1.0


@pytest.mark.parametrize("size", [0, MAX_BATCH + 1])
def test_batch_size_limits(served, size):
    client, _ = served
    bookings = (synthetic_bookings(1) * size) if size else []
    assert client.post("/predict_batch", json={"bookings": bookings}).status_code == 422


def test_refuses_to_start_without_a_champion(tracked):
    uri, _ = tracked
    with pytest.raises(LookupError, match="register"), TestClient(create_app(uri, "t-api-empty")):
        pass


def test_refuses_a_champion_that_needs_columns_the_api_does_not_accept(tracked):
    uri, results = tracked
    name = "t-api-new-schema"
    wider = [*DEFAULT_FEATURES, "country"]
    promote_if_better(results["hgb_default"], uri, features=wider, name=name)
    with pytest.raises(RuntimeError, match="country"), TestClient(create_app(uri, name)):
        pass
