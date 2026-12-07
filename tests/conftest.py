import os

import pytest

from src.training.train import train_all
from tests.synthetic import synthetic_design


@pytest.fixture(scope="session", autouse=True)
def prediction_log_in_tmp(tmp_path_factory):
    """Apps built without an explicit log path write to a temporary folder, not to logs/."""
    os.environ["PREDICTION_LOG"] = str(tmp_path_factory.mktemp("logs") / "predictions.jsonl")


@pytest.fixture(scope="session")
def tracked(tmp_path_factory):
    """Train once into a throwaway MLflow store: (tracking URI, results by candidate)."""
    root = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{root / 'mlflow.db'}"
    results = train_all(
        synthetic_design(), uri, (root / "artifacts").as_uri(), tags={"git_commit": "test"}
    )
    return uri, {r["candidate"]: r for r in results}
