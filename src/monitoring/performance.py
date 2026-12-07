"""Model performance on the test split, from what the deployed API actually scored.

The production check (production.py) monitors inputs: rejections, quality and drift. It does
not use labels. This step adds the other half of the stage 4 baseline: how good were the
API's decisions on the clean test set, compared with validation?

It reads the run's prediction log (PR #10) and the test labels, and:
    1. takes the clean batch's lines: the check sends the clean test set first, in file order,
       so with a log that was empty before the run they are its first lines
    2. matches them to the test rows in order and checks that every logged booking equals its
       test row (rows the API rejected are skipped and counted; any other mismatch stops)
    3. checks that every logged label is probability >= the champion's stored threshold
    4. computes PR-AUC, ROC-AUC and, at that threshold, cost per 1,000 bookings, precision,
       recall and flagged share (src/training/evaluate.py, the same code as validation)

The threshold is the one frozen on validation and stored on the model version. It is never
re-chosen on the test split, and nothing is retuned on these numbers.

The test split is read only through `load_holdout(confirm=True)`, from the command line only
with --confirm-holdout, after the one-time production check has run.

Usage, after the production check on the test split (see its docstring):
    python -m src.monitoring.performance --log logs/predictions.jsonl \\
        --tracking-uri http://127.0.0.1:5000 --confirm-holdout
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.columns import CATEGORICAL_ALL, DEFAULT_FEATURES, TARGET
from src.data.splits import REPO_ROOT
from src.monitoring.production import CLEAN, load_holdout, read_prediction_log
from src.training.evaluate import summary
from src.training.train import COST_RATIO


def _key(row: dict) -> tuple:
    """A booking's 18 inputs in a form where the CSV row and the logged row compare equal."""

    def norm(column: str, v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return str(v) if column in CATEGORICAL_ALL else float(v)

    return tuple(norm(c, row[c]) for c in DEFAULT_FEATURES)


def align(test: pd.DataFrame, logged: pd.DataFrame) -> list[int]:
    """Positions of the test rows that the logged rows are, in order.

    The API keeps the order of the rows it accepts, so a test row that does not match the next
    logged row was rejected and is skipped. Raises ValueError if some logged row is left
    unmatched: the log is not this test set, in this order.
    """
    test_keys = [_key(r) for r in test[DEFAULT_FEATURES].to_dict(orient="records")]
    log_keys = [_key(r) for r in logged[DEFAULT_FEATURES].to_dict(orient="records")]
    matched, j = [], 0
    for i, key in enumerate(test_keys):
        if j < len(log_keys) and key == log_keys[j]:
            matched.append(i)
            j += 1
    if j != len(log_keys):
        raise ValueError(
            f"logged row {j} does not match any remaining test row: the log does not start with "
            "this run's clean batch (use a log that was empty before the production check)"
        )
    return matched


def performance(
    test: pd.DataFrame, logged: pd.DataFrame, threshold: float, r: float = COST_RATIO
) -> dict:
    """Metrics of the logged predictions against the test labels, at the stored threshold."""
    matched = align(test, logged)
    y = test[TARGET].to_numpy()[matched]
    p = logged["log_probability"].to_numpy(dtype=float)
    label = logged["log_label"].to_numpy(dtype=int)
    if not np.array_equal(label, (p >= threshold).astype(int)):
        raise ValueError(f"some logged labels are not probability >= {threshold}")
    at_threshold = summary(y, label == 1, r)
    return {
        "rows": {"test": len(test), "scored": len(matched), "rejected": len(test) - len(matched)},
        "threshold": threshold,
        "cost_ratio": r,
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        **at_threshold,
        "cost_per_1000_flag_nothing": summary(y, np.zeros(len(y), dtype=bool), r)["cost_per_1000"],
    }


def validation_metrics(tracking_uri: str, model: dict) -> dict:
    """The champion's validation cost and PR-AUC, from its registry tags."""
    from mlflow import MlflowClient

    tags = MlflowClient(tracking_uri).get_model_version(model["model"], model["version"]).tags
    return {"cost_per_1000": float(tags["val_cost_per_1000"]), "pr_auc": float(tags["val_pr_auc"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", type=Path, required=True, help="the API's prediction log")
    parser.add_argument("--check", type=Path, default=REPO_ROOT / "docs/production_check_test.json",
                        help="the production check's results on the test split")
    parser.add_argument("--tracking-uri", default=None,
                        help="the registry, to add the champion's validation metrics")
    parser.add_argument("--confirm-holdout", action="store_true",
                        help="required: reads data/holdout/ (after the one-time production check)")
    args = parser.parse_args()

    check = json.loads(args.check.read_text())
    if check["split"] != "test":
        raise ValueError(f"{args.check} is a run on {check['split']!r}, not the test split")
    model = check["model"]
    n_clean = check["results"][CLEAN]["api"]["accepted"]
    logged = read_prediction_log(args.log).head(n_clean)
    if len(logged) != n_clean:
        raise ValueError(f"the log has {len(logged)} lines, the clean batch scored {n_clean}")
    semvers = set(logged["log_semver"])
    if semvers != {model["semver"]}:
        raise ValueError(f"the log's semver {sorted(semvers)} is not the checked {model['semver']}")

    test = load_holdout(confirm=args.confirm_holdout)
    result = {"model": model, "split": "test", **performance(test, logged, model["threshold"])}
    if args.tracking_uri:
        result["validation"] = validation_metrics(args.tracking_uri, model)

    out = REPO_ROOT / "docs" / "production_performance_test.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    rows = result["rows"]
    print(f"{model['model']} v{model['semver']} (version {model['version']}), "
          f"threshold {model['threshold']}: {rows['scored']} of {rows['test']} test bookings "
          f"scored, {rows['rejected']} rejected")
    val = result.get("validation", {})
    for name in ("cost_per_1000", "pr_auc", "precision", "recall", "flagged_share"):
        print(f"  {name:16s} test {result[name]!s:>8}   validation {val.get(name, '-')!s:>8}")
    print(f"  flag nothing     test {result['cost_per_1000_flag_nothing']:>8}")
    print(f"wrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
