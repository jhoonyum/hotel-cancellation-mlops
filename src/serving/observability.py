"""Prometheus metrics and the prediction log of the API.

Each app gets its own CollectorRegistry, so tests can build several apps without clashing.
The prediction log is JSON Lines: one line per scored booking, read by the monitoring step.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

from prometheus_client import CollectorRegistry, Counter, Histogram

ENDPOINTS = {"/predict", "/predict_batch", "/health", "/metrics"}


class Observability:
    def __init__(self, log_path: Path | None) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "api_requests_total", "HTTP requests", ["endpoint", "status"], registry=r
        )
        self.rejected = Counter(
            "api_rejected_requests_total",
            "Requests rejected by validation (422)",
            ["endpoint"],
            registry=r,
        )
        self.latency = Histogram(
            "api_request_seconds", "Request latency", ["endpoint"], registry=r
        )
        self.predictions = Counter(
            "predictions_total", "Bookings scored", ["label", "semver"], registry=r
        )
        self.probability = Histogram(
            "prediction_probability",
            "Predicted cancellation probability",
            buckets=[i / 10 for i in range(1, 11)],
            registry=r,
        )
        self.unseen = Counter(
            "unseen_category_total",
            "Category values never seen in training",
            ["column"],
            registry=r,
        )
        self.log_path = log_path
        self._lock = threading.Lock()
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, endpoint, bookings, predictions, semver, known_categories) -> None:
        """Count every scored booking and append it to the prediction log."""
        ts = datetime.now(UTC).isoformat()
        lines = []
        for booking, pred in zip(bookings, predictions, strict=True):
            self.predictions.labels(label=str(pred.label), semver=semver).inc()
            self.probability.observe(pred.probability)
            for column, known in known_categories.items():
                if getattr(booking, column) not in known:
                    self.unseen.labels(column=column).inc()
            lines.append(
                json.dumps(
                    {
                        "ts": ts,
                        "endpoint": endpoint,
                        "semver": semver,
                        "probability": pred.probability,
                        "label": pred.label,
                        "booking": booking.model_dump(),
                    }
                )
            )
        if self.log_path is not None:
            with self._lock, self.log_path.open("a") as f:
                f.write("\n".join(lines) + "\n")


def known_categories(model) -> dict[str, set]:
    """Category values the model saw in training, read from its fitted encoder."""
    for name, encoder, columns in model.named_steps["pre"].transformers_:
        if name == "cat":
            return {c: set(cats) for c, cats in zip(columns, encoder.categories_, strict=True)}
    return {}