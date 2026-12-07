"""Prometheus metrics and the prediction log of the API.

Each app gets its own CollectorRegistry, so tests can build several apps without clashing.
The prediction log is JSON Lines: one line per scored booking, read by the monitoring step.

A failed log write never fails a prediction: it is counted in prediction_log_errors_total and
logged as a warning. Whether the log can be written at all is checked once at startup
(check_writable), so a wrong mount fails loudly instead of silently dropping every line.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path

from prometheus_client import CollectorRegistry, Counter, Histogram

ENDPOINTS = {"/predict", "/predict_batch", "/health", "/metrics"}

logger = logging.getLogger(__name__)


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
        self.log_errors = Counter(
            "prediction_log_errors_total",
            "Scored bookings that could not be written to the prediction log",
            registry=r,
        )
        self.log_path = log_path
        self._lock = threading.Lock()

    def start_series(self, columns, semver: str) -> None:
        """Create every labeled series at 0 before the first request.

        Prometheus computes rate() and increase() from the difference between two scrapes. A
        labeled series that first appears already at, say, 12,828 (one batch of upper-case
        hotel names, all scored between two scrapes) has no earlier sample, so its whole jump
        is invisible: the rate stays 0 and the alert on it never fires. Starting each series
        at 0 when the app starts makes the first burst count.
        """
        for endpoint in ("/predict", "/predict_batch"):
            self.rejected.labels(endpoint)
            self.requests.labels(endpoint, "500")  # ApiServerErrors: the first 5xx burst counts
        for column in columns:
            self.unseen.labels(column=column)
        for label in ("0", "1"):
            self.predictions.labels(label=label, semver=semver)

    def check_writable(self) -> None:
        """Create the log's folder and open the log for appending; raise if that fails.

        Called at startup, not in __init__, so importing the app creates no folder.
        """
        if self.log_path is None:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a"):
                pass
        except OSError as e:
            raise RuntimeError(
                f"cannot write the prediction log at {self.log_path}: {e}. With docker compose "
                "on Linux, create the mounted folder writable first: mkdir -p logs && "
                "chmod 777 logs"
            ) from e

    def record(self, endpoint, bookings, predictions, semver, known_categories) -> None:
        """Append every scored booking to the prediction log, then count it."""
        ts = datetime.now(UTC).isoformat()
        if self.log_path is not None:
            lines = [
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
                for booking, pred in zip(bookings, predictions, strict=True)
            ]
            try:
                with self._lock, self.log_path.open("a") as f:
                    f.write("\n".join(lines) + "\n")
            except OSError as e:  # the prediction is still returned
                self.log_errors.inc(len(lines))
                logger.warning("could not write %d lines to %s: %s", len(lines), self.log_path, e)
        for booking, pred in zip(bookings, predictions, strict=True):
            self.predictions.labels(label=str(pred.label), semver=semver).inc()
            self.probability.observe(pred.probability)
            for column, known in known_categories.items():
                if getattr(booking, column) not in known:
                    self.unseen.labels(column=column).inc()


def known_categories(model) -> dict[str, set]:
    """Category values the model saw in training, read from its fitted encoder."""
    for name, encoder, columns in model.named_steps["pre"].transformers_:
        if name == "cat":
            return {c: set(cats) for c, cats in zip(columns, encoder.categories_, strict=True)}
    return {}
