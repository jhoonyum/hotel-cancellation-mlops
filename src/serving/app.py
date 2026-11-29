"""Prediction API: serves the registry's champion model over HTTP.

Run from the repo root:
    uvicorn src.serving.app:app --port 8000     # interactive docs at http://127.0.0.1:8000/docs

Endpoints:
    GET  /health          the model being served (version, semver, threshold)
    POST /predict         one booking  -> probability, label, threshold, version, semver
    POST /predict_batch   up to MAX_BATCH bookings -> one prediction each, in request order

The champion is loaded once at startup from MLFLOW_TRACKING_URI (default: the local
mlflow.db). The app refuses to start when nothing is registered, or when the champion needs
input columns that `Booking` does not accept (a major model version needs a new API).

A booking gets label 1 when its predicted cancellation probability is at or above the
threshold stored on the model version. The model's own predict() is never used: it cuts at
sklearn's default 0.5.

Not here yet (stage 4): request logging and Prometheus metrics. Both belong in `_score`,
where every prediction passes.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI

from src.data.columns import NUMERIC_ALL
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


def create_app(tracking_uri: str | None = None, model_name: str = MODEL_NAME) -> FastAPI:
    """Build the API. `tracking_uri` defaults to $MLFLOW_TRACKING_URI, then the local store."""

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
        yield

    app = FastAPI(
        title="Hotel cancellation prediction API",
        description="Scores bookings with the registry's champion model.",
        lifespan=lifespan,
    )

    def champion() -> Champion:
        return app.state.champion

    def model_info() -> ModelInfo:
        c = champion()
        return ModelInfo(threshold=c.threshold, version=c.version, semver=c.semver)

    def _score(bookings: list[Booking]) -> list[Prediction]:
        c = champion()
        rows = pd.DataFrame([b.model_dump() for b in bookings])[c.features]
        numeric = [col for col in c.features if col in NUMERIC_ALL]
        rows[numeric] = rows[numeric].astype(float)  # None (missing children) becomes NaN
        p = c.model.predict_proba(rows)[:, 1]
        return [Prediction(probability=float(x), label=int(x >= c.threshold)) for x in p]

    @app.get("/health")
    def health() -> Health:
        return Health(status="ok", model=model_name, **model_info().model_dump())

    @app.post("/predict")
    def predict(booking: Booking) -> PredictResponse:
        (prediction,) = _score([booking])
        return PredictResponse(**prediction.model_dump(), **model_info().model_dump())

    @app.post("/predict_batch")
    def predict_batch(batch: BatchRequest) -> BatchResponse:
        return BatchResponse(predictions=_score(batch.bookings), **model_info().model_dump())

    return app


app = create_app()
