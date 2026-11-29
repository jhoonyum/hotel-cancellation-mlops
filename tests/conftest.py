import pytest

from src.training.train import train_all
from tests.synthetic import synthetic_design


@pytest.fixture(scope="session")
def tracked(tmp_path_factory):
    """Train once into a throwaway MLflow store: (tracking URI, results by candidate)."""
    root = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{root / 'mlflow.db'}"
    results = train_all(
        synthetic_design(), uri, (root / "artifacts").as_uri(), tags={"git_commit": "test"}
    )
    return uri, {r["candidate"]: r for r in results}
