"""Registry tests: champion-challenger, semver, and what serving loads.

Each test registers under its own model name in the shared `tracked` store, so tests do not
see each other's champions. `challenger()` gives a trained run a chosen validation cost, to
drive the champion-challenger rule directly.
"""

import pytest
from mlflow import MlflowClient

from src.data.columns import DEFAULT_FEATURES
from src.training.registry import (
    CHAMPION,
    load_champion,
    next_semver,
    promote_if_better,
    select_best,
)
from tests.synthetic import synthetic_design


def challenger(result: dict, cost: float) -> dict:
    return {**result, "cost_per_1000": cost}


@pytest.mark.parametrize(
    ("current", "bump", "expected"),
    [
        (None, "minor", "1.0.0"),
        ("1.0.0", "minor", "1.1.0"),
        ("1.1.0", "patch", "1.1.1"),
        ("1.1.1", "major", "2.0.0"),
    ],
)
def test_next_semver(current, bump, expected):
    assert next_semver(current, bump) == expected


def test_next_semver_rejects_unknown_bump():
    with pytest.raises(ValueError):
        next_semver("1.0.0", "huge")


def test_select_best_takes_lowest_cost_then_higher_pr_auc():
    runs = [
        {"candidate": "a", "cost_per_1000": 260.0, "pr_auc": 0.80},
        {"candidate": "b", "cost_per_1000": 250.0, "pr_auc": 0.70},
        {"candidate": "c", "cost_per_1000": 250.0, "pr_auc": 0.75},
    ]
    assert select_best(runs)["candidate"] == "c"


def test_first_model_becomes_champion_1_0_0_with_its_threshold(tracked):
    uri, results = tracked
    version = promote_if_better(results["hgb_default"], uri, name="t-first")
    assert int(version.version) == 1
    assert CHAMPION in version.aliases
    assert version.tags["semver"] == "1.0.0"
    assert float(version.tags["threshold"]) == results["hgb_default"]["threshold"]
    assert version.tags["features"] == ",".join(DEFAULT_FEATURES)


def test_challenger_must_strictly_beat_the_champion(tracked):
    uri, results = tracked
    name = "t-challenge"
    client = MlflowClient(uri)
    promote_if_better(challenger(results["hgb_default"], 250.0), uri, name=name)

    assert promote_if_better(challenger(results["logreg"], 250.0), uri, name=name) is None  # tie
    assert promote_if_better(challenger(results["logreg"], 260.0), uri, name=name) is None  # worse
    assert len(client.search_model_versions(f"name='{name}'")) == 1  # losers are not registered

    better = promote_if_better(challenger(results["logreg"], 240.0), uri, name=name)
    assert int(better.version) == 2 and better.tags["semver"] == "1.1.0"
    assert int(client.get_model_version_by_alias(name, CHAMPION).version) == 2  # alias moved


def test_schema_change_needs_a_major_bump(tracked):
    uri, results = tracked
    name = "t-schema"
    promote_if_better(challenger(results["hgb_default"], 250.0), uri, name=name)
    fewer = DEFAULT_FEATURES[:-1]
    with pytest.raises(ValueError, match="major"):
        promote_if_better(challenger(results["logreg"], 200.0), uri, features=fewer, name=name)
    version = promote_if_better(
        challenger(results["logreg"], 200.0), uri, bump="major", features=fewer, name=name
    )
    assert version.tags["semver"] == "2.0.0"


def test_load_champion_gives_serving_model_threshold_and_version(tracked):
    uri, results = tracked
    name = "t-load"
    promote_if_better(results["hgb_default"], uri, name=name)
    champion = load_champion(uri, name=name)
    rows = synthetic_design().query("split == 'val'")[champion.features].head(5)
    p = champion.model.predict_proba(rows)[:, 1]
    assert p.shape == (5,)
    assert champion.threshold == results["hgb_default"]["threshold"]
    assert (champion.version, champion.semver) == ("1", "1.0.0")
    assert champion.features == DEFAULT_FEATURES


def test_load_champion_fails_loudly_when_nothing_is_registered(tracked):
    uri, _ = tracked
    with pytest.raises(LookupError, match="register"):
        load_champion(uri, name="t-none")
