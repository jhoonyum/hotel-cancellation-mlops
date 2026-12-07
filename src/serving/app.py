"""Prediction API: serves the registry's champion model over HTTP.

Run from the repo root:
    uvicorn src.serving.app:app --port 8000     # interactive docs at http://127.0.0.1:8000/docs

Endpoints:
    GET  /health          the model being served (version, semver, threshold)
    POST /predict         one booking  -> probability, label, threshold, version, semver
    POST /predict_batch   up to MAX_BATCH bookings -> one prediction each, in request order
    GET  /metrics         Prometheus metrics (src/serving/observability.py)

The champion is loaded once at startup from MLFLOW_TRACKING_URI (default: the local
mlflow.db). The app refuses to start when nothing is registered, or when the champion needs
input columns that `Booking` does not accept (a major model version needs a new API).

A booking gets label 1 when its predicted cancellation probability is at or above the
threshold stored on the model version. The model's own predict() is never used: it cuts at
sklearn's default 0.5.

Monitoring: every scored booking is appended to the prediction log (JSON Lines, path from
PREDICTION_LOG, default logs/predictions.jsonl), and every request is counted by endpoint
and status code. Requests rejected by input validation (HTTP 422) and category values the
model never saw in training have their own counters. The app refuses to start when the
prediction log cannot be written; a write that fails later is counted
(prediction_log_errors_total) and the prediction is still returned.
"""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.data.columns import NUMERIC_ALL
from src.serving.observability import ENDPOINTS, Observability, known_categories
from src.serving.schemas import (
    BatchRequest,
    BatchResponse,
    Booking,
    Health,
    ModelInfo,
    Prediction,
    PredictResponse,
)
from src.training.registry import MODEL_NAME, Champion, load_champion
from src.training.train import DEFAULT_TRACKING_URI

DEFAULT_PREDICTION_LOG = "logs/predictions.jsonl"


def create_app(
    tracking_uri: str | None = None,
    model_name: str = MODEL_NAME,
    prediction_log: str | Path | None = None,
) -> FastAPI:
    """Build the API. `tracking_uri` defaults to $MLFLOW_TRACKING_URI, then the local store.
    `prediction_log` defaults to $PREDICTION_LOG, then logs/predictions.jsonl."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
        champion = load_champion(uri, name=model_name)  # LookupError if none: do not start
        unknown = sorted(set(champion.features) - set(Booking.model_fields))
        if unknown:
            raise RuntimeError(
                f"{model_name} {champion.semver} needs input columns the API does not accept: "
                f"{unknown}. A new input schema (major version) needs a new API."
            )
        app.state.champion = champion
        app.state.known = known_categories(champion.model)
        obs.start_series(app.state.known, champion.semver)  # so first bursts show in rate()
        obs.check_writable()  # RuntimeError if the log cannot be written: do not start
        yield

    app = FastAPI(
        title="Hotel cancellation prediction API",
        description="Scores bookings with the registry's champion model.",
        lifespan=lifespan,
    )

    log = prediction_log or os.environ.get("PREDICTION_LOG", DEFAULT_PREDICTION_LOG)
    obs = Observability(Path(log))

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        """Count every request by endpoint and status code, and time it."""
        endpoint = request.url.path if request.url.path in ENDPOINTS else "other"
        start = time.perf_counter()
        status = 500  # stays 500 if the endpoint raises
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            obs.latency.labels(endpoint).observe(time.perf_counter() - start)
            obs.requests.labels(endpoint, str(status)).inc()
            if status == 422:
                obs.rejected.labels(endpoint).inc()

    def champion() -> Champion:
        return app.state.champion

    def model_info() -> ModelInfo:
        c = champion()
        return ModelInfo(threshold=c.threshold, version=c.version, semver=c.semver)

    def _score(bookings: list[Booking], endpoint: str) -> list[Prediction]:
        c = champion()
        rows = pd.DataFrame([b.model_dump() for b in bookings])[c.features]
        numeric = [col for col in c.features if col in NUMERIC_ALL]
        rows[numeric] = rows[numeric].astype(float)  # None (missing children) becomes NaN
        p = c.model.predict_proba(rows)[:, 1]
        preds = [Prediction(probability=float(x), label=int(x >= c.threshold)) for x in p]
        obs.record(endpoint, bookings, preds, c.semver, app.state.known)
        return preds

    @app.get("/health")
    def health() -> Health:
        return Health(status="ok", model=model_name, **model_info().model_dump())

    @app.post("/predict")
    def predict(booking: Booking) -> PredictResponse:
        (prediction,) = _score([booking], "/predict")
        return PredictResponse(**prediction.model_dump(), **model_info().model_dump())

    @app.post("/predict_batch")
    def predict_batch(batch: BatchRequest) -> BatchResponse:
        preds = _score(batch.bookings, "/predict_batch")
        return BatchResponse(predictions=preds, **model_info().model_dump())

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        """Prometheus scrapes this endpoint."""
        return Response(generate_latest(obs.registry), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()