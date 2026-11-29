"""Model registry: deliver the best run as a versioned model that serving loads by alias.

Champion-challenger (docs/stage1_decisions.md, section 6): a model is registered only if it
beats the current champion on validation cost at r = 2, and the `champion` alias then moves
to it. So every registered version was champion at some point; candidates that lose stay as
runs in experiment tracking. Both costs come from the same validation split; if the data
version changes, retrain the champion on it too before comparing.

Semantic versioning (team decision T-09), stored as the `semver` tag on each version. MLflow
numbers versions 1, 2, 3, ... on its own; `semver` is our label on top:
    major  input schema changed (a different feature list)
    minor  retrained, or a new algorithm or settings, same schema
    patch  small fix, such as a new threshold for the same model

Serving loads the champion with `load_champion()` and flags a booking when
predict_proba >= threshold (the `threshold` tag). Never use the model's predict(): it cuts
at sklearn's default 0.5, not at the cost-minimizing threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from sklearn.base import BaseEstimator

from src.data.columns import DEFAULT_FEATURES

MODEL_NAME = "hotel-cancellation-model"
CHAMPION = "champion"
BUMPS = ("major", "minor", "patch")
# What MLflow answers when the registered model, or its champion alias, does not exist yet.
_NOT_FOUND = {"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"}


@dataclass(frozen=True)
class Champion:
    """Everything serving needs from the registry."""

    model: BaseEstimator  # sklearn Pipeline: raw booking columns in
    threshold: float  # flag a booking when predict_proba >= threshold
    version: str  # MLflow version number, as text ("1", "2", ...)
    semver: str
    features: list[str]  # input columns, in order


def select_best(results: list[dict]) -> dict:
    """The candidate with the lowest validation cost; ties go to the higher PR-AUC."""
    return min(results, key=lambda r: (r["cost_per_1000"], -r["pr_auc"]))


def next_semver(current: str | None, bump: str) -> str:
    """The version after `current` (None means nothing is registered yet: 1.0.0)."""
    if bump not in BUMPS:
        raise ValueError(f"bump must be one of {BUMPS}, got {bump!r}")
    if current is None:
        return "1.0.0"
    major, minor, patch = (int(part) for part in current.split("."))
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def current_champion(client: MlflowClient, name: str = MODEL_NAME) -> ModelVersion | None:
    """The version the champion alias points to, or None if there is no champion yet."""
    try:
        return client.get_model_version_by_alias(name, CHAMPION)
    except MlflowException as err:
        if err.error_code in _NOT_FOUND:
            return None
        raise


def promote_if_better(
    result: dict,
    tracking_uri: str,
    bump: str = "minor",
    features: list[str] = DEFAULT_FEATURES,
    name: str = MODEL_NAME,
) -> ModelVersion | None:
    """Register `result` (one entry of `train_all`'s output) as the new champion if it wins.

    Returns the new model version, or None when the challenger does not beat the champion
    (nothing is registered then). Raises ValueError when the feature list differs from the
    champion's but `bump` is not "major".
    """
    client = MlflowClient(tracking_uri)
    champion = current_champion(client, name)
    if champion is not None:
        if not result["cost_per_1000"] < float(champion.tags["val_cost_per_1000"]):
            return None
        if champion.tags["features"] != ",".join(features) and bump != "major":
            raise ValueError("the feature list changed: an input schema change needs bump='major'")
    semver = next_semver(champion.tags["semver"] if champion else None, bump)

    mlflow.set_tracking_uri(tracking_uri)
    version = mlflow.register_model(
        result["model_uri"],
        name,
        tags={
            "semver": semver,
            "threshold": str(result["threshold"]),
            "cost_ratio": str(result["cost_ratio"]),
            "val_cost_per_1000": str(result["cost_per_1000"]),
            "val_pr_auc": str(round(result["pr_auc"], 4)),
            "candidate": result["candidate"],
            "run_id": result["run_id"],
            "features": ",".join(features),
        },
    ).version
    client.update_model_version(
        name,
        version,
        description=(
            f"{result['candidate']} (semver {semver}): validation cost "
            f"{result['cost_per_1000']} per 1,000 bookings at r = {result['cost_ratio']:g}, "
            f"threshold {result['threshold']}"
        ),
    )
    client.set_registered_model_alias(name, CHAMPION, version)
    return client.get_model_version(name, version)


def load_champion(tracking_uri: str, name: str = MODEL_NAME) -> Champion:
    """Load the champion model with its threshold and version. Raises LookupError if none."""
    client = MlflowClient(tracking_uri)
    champion = current_champion(client, name)
    if champion is None:
        raise LookupError(
            f"no {CHAMPION!r} alias on {name!r} at {tracking_uri}: train and register first "
            "(python -m src.training.train --register)"
        )
    mlflow.set_tracking_uri(tracking_uri)
    # Load the exact version read above, even if the alias moves in the meantime.
    model = mlflow.sklearn.load_model(f"models:/{name}/{champion.version}")
    return Champion(
        model=model,
        threshold=float(champion.tags["threshold"]),
        version=str(champion.version),
        semver=champion.tags["semver"],
        features=champion.tags["features"].split(","),
    )
