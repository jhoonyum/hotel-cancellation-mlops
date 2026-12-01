"""Calibrate the drift alert on clean data: train as reference, validation windows as current.

Every validation row is clean (no corruption), so a good alert stays silent on all of them. The
script runs the drift report (src/monitoring/drift.py) at several per-column thresholds on these
clean windows:
    validation      all of January to March 2017
    month           each validation month on its own
    sample          random 1,000-row samples of validation, standing in for smaller batches

Selection rule, per threshold:
    alert count     the most columns drifted in any clean window, plus 2 (the minimum that keeps
                    clean data silent, plus one column of headroom: three months of clean data
                    do not show every season)
    eligible        the alert count is at most a third of the monitored columns, so an alert
                    does not need most of the data to shift
The selected threshold is the smallest eligible one (the most sensitive per column), and the
alert share is the alert count over the number of columns, rounded down to two decimals.

Only train and validation are loaded (load_design_data); data/holdout/ is never read.

Usage:
    python -m src.monitoring.calibrate     # docs/drift_calibration.json (about 2.5 min)
"""

from __future__ import annotations

import json
import math
import warnings

import evidently
import pandas as pd

from src.data.splits import REPO_ROOT, load_design_data
from src.monitoring.drift import (
    DEFAULT_ALERT_SHARE,
    DEFAULT_THRESHOLD,
    MONITORED,
    drift_report,
)

RESULTS_PATH = REPO_ROOT / "docs" / "drift_calibration.json"
THRESHOLDS = (0.1, 0.15, 0.2, 0.25, 0.3)
SAMPLE_ROWS = 1000
N_SAMPLES = 10
SEED = 0
HEADROOM_COLUMNS = 1


def clean_windows(val: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The validation quarter, each validation month, and seeded random samples."""
    windows = {"validation": val}
    for month, part in val.groupby(val["arrival_date"].dt.to_period("M")):
        windows[f"month {month}"] = part
    for i in range(N_SAMPLES):
        windows[f"sample {i}"] = val.sample(SAMPLE_ROWS, random_state=SEED + i)
    return windows


def alert_rule(max_clean_drifted: int, n_columns: int) -> dict:
    """Smallest alert count that stays silent on clean data, plus headroom, and its share."""
    alert_count = max_clean_drifted + 1 + HEADROOM_COLUMNS
    return {
        "alert_count": alert_count,
        "alert_share": math.floor(100 * alert_count / n_columns) / 100,
        "eligible": alert_count <= n_columns // 3,
    }


def select(by_threshold: dict[str, dict]) -> dict:
    """Pick the smallest eligible threshold; fail if none is eligible."""
    eligible = [t for t in by_threshold if by_threshold[t]["eligible"]]
    if not eligible:
        raise RuntimeError("no threshold keeps clean data silent with a third of columns or fewer")
    best = min(eligible, key=float)
    return {"threshold": float(best), "alert_share": by_threshold[best]["alert_share"]}


def calibrate(df: pd.DataFrame) -> dict:
    """Run every threshold on every clean window and apply the selection rule."""
    if set(df["split"]) != {"train", "val"}:
        found = sorted(set(df["split"]))
        raise ValueError(f"calibration uses train and validation only, got splits {found}")
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    windows = clean_windows(val)
    n = len(MONITORED)

    by_threshold = {}
    for t in THRESHOLDS:
        runs = {
            name: drift_report(train, w, threshold=t, alert_share=1.0)
            for name, w in windows.items()
        }
        worst = max(len(r.drifted_columns) for r in runs.values())
        by_threshold[str(t)] = {
            "max_clean_drifted": worst,
            "max_clean_share": round(worst / n, 4),
            **alert_rule(worst, n),
            "windows": {
                name: {"drifted": len(r.drifted_columns), "columns": r.drifted_columns}
                for name, r in runs.items()
            },
        }
    selected = select(by_threshold)

    # Re-run the selected settings: no clean window may alert.
    check = {
        name: drift_report(train, w, selected["threshold"], selected["alert_share"])
        for name, w in windows.items()
    }
    alerting = [name for name, r in check.items() if r.alert]
    if alerting:
        raise RuntimeError(f"selected settings alert on clean windows: {alerting}")

    full = check["validation"]
    return {
        "scope": "train as reference, validation windows as current; data/holdout/ is never read",
        "evidently_version": evidently.__version__,
        "monitored_columns": MONITORED,
        "methods": full.methods,
        "reference_rows": len(train),
        "windows": {name: len(w) for name, w in windows.items()},
        "sampling": {"rows": SAMPLE_ROWS, "samples": N_SAMPLES, "seed": SEED},
        "rule": (
            "alert count = most columns drifted in any clean window + 1 + "
            f"{HEADROOM_COLUMNS} headroom; eligible if at most a third of columns; "
            "select the smallest eligible threshold; alert share = alert count / columns, "
            "rounded down to 2 decimals"
        ),
        "by_threshold": by_threshold,
        "selected": selected | {"clean_windows_alerting": alerting},
        "validation_at_selected": full.to_dict(),
    }


def main() -> None:
    warnings.filterwarnings("ignore")
    results = calibrate(load_design_data())
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")

    print(f"{'threshold':>9s} {'max clean drifted':>17s} {'alert count':>11s} {'eligible':>8s}")
    for t, row in results["by_threshold"].items():
        print(
            f"{t:>9s} {row['max_clean_drifted']:>17d} {row['alert_count']:>11d} "
            f"{row['eligible']!s:>8s}"
        )
    chosen = results["selected"]
    print(f"selected: threshold {chosen['threshold']}, alert share {chosen['alert_share']}")
    if (chosen["threshold"], chosen["alert_share"]) != (DEFAULT_THRESHOLD, DEFAULT_ALERT_SHARE):
        print("note: src/monitoring/drift.py defaults differ from the selected values")
    print(f"wrote {RESULTS_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
