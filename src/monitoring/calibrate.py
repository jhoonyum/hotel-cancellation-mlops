"""Calibrate the monitoring alerts on clean data: train as reference, validation windows as current.

Every validation row is clean (no corruption), so a good alert stays silent on all of them. The
script runs the checks on these clean windows:
    validation      all of January to March 2017
    month           each validation month on its own
    sample          random 1,000-row samples of validation, standing in for smaller batches

Drift share rule (src/monitoring/drift.py), per threshold:
    alert count     the most columns drifted in any clean window, plus 2 (the minimum that keeps
                    clean data silent, plus one column of headroom: three months of clean data
                    do not show every season)
    eligible        the alert count is at most a third of the monitored columns, so an alert
                    does not need most of the data to shift
The selected threshold is the smallest eligible one (the most sensitive per column), and the
alert share is the alert count over the number of columns, rounded down to two decimals.

Drift severe rule: the highest drift score of any column in any clean window, times 1.5,
rounded up to two decimals. One column at or above it raises the alert.

Quality tolerance (src/monitoring/quality.py): the largest share of rows breaking any check in
any clean window, times 5, rounded up to 0.1% and at least 0.1%.

All three levels come from clean data only; the corruption scenarios (src/monitoring/simulate.py)
play no part in choosing them. A final pass runs the full monitor with the selected levels and
fails if any clean window alerts. Only train and validation are loaded (load_design_data);
data/holdout/ is never read.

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
    DEFAULT_SEVERE_THRESHOLD,
    DEFAULT_THRESHOLD,
    MONITORED,
    drift_report,
)
from src.monitoring.monitor import check_batch
from src.monitoring.quality import DEFAULT_TOLERANCE, build_profile, violation_shares

RESULTS_PATH = REPO_ROOT / "docs" / "drift_calibration.json"
THRESHOLDS = (0.1, 0.15, 0.2, 0.25, 0.3)
SAMPLE_ROWS = 1000
N_SAMPLES = 10
SEED = 0
HEADROOM_COLUMNS = 1
SEVERE_MARGIN = 1.5
TOLERANCE_MARGIN = 5
MIN_TOLERANCE = 0.001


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


def severe_level(max_clean_score: float) -> float:
    """Highest clean score times the margin, rounded up to two decimals."""
    return math.ceil(round(100 * SEVERE_MARGIN * max_clean_score, 6)) / 100


def tolerance_level(max_clean_share: float) -> float:
    """Worst clean violation share times the margin, rounded up to 0.1%, at least 0.1%."""
    return max(MIN_TOLERANCE, math.ceil(round(1000 * TOLERANCE_MARGIN * max_clean_share, 6)) / 1000)


def calibrate(df: pd.DataFrame) -> dict:
    """Run every check on every clean window and apply the selection rules."""
    if set(df["split"]) != {"train", "val"}:
        found = sorted(set(df["split"]))
        raise ValueError(f"calibration uses train and validation only, got splits {found}")
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    windows = clean_windows(val)
    n = len(MONITORED)

    # Drift share rule: one run per threshold and window, severe rule off.
    by_threshold, scores = {}, {}
    for t in THRESHOLDS:
        runs = {
            name: drift_report(train, w, threshold=t, alert_share=1.0, severe_threshold=math.inf)
            for name, w in windows.items()
        }
        scores = {name: r.scores for name, r in runs.items()}  # the same at every threshold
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

    # Drift severe rule: from the highest score any column reaches on clean data.
    max_score = {c: max(s[c] for s in scores.values()) for c in MONITORED}
    top = max(max_score, key=max_score.get)
    selected["severe_threshold"] = severe_level(max_score[top])

    # Quality tolerance: from the worst share of rows breaking a check on clean data.
    profile = build_profile(train)
    worst_share, worst_at = 0.0, None
    for name, w in windows.items():
        for c, by_check in violation_shares(w, profile).items():
            for check, share in by_check.items():
                excess = share - profile.missing[c] if check == "missing_values" else share
                if excess > worst_share:
                    worst_share, worst_at = excess, {"window": name, "column": c, "check": check}
    selected["tolerance"] = tolerance_level(worst_share)

    # Final pass with every selected level: no clean window may alert.
    final = {
        name: check_batch(
            train,
            w,
            profile=profile,
            tolerance=selected["tolerance"],
            threshold=selected["threshold"],
            alert_share=selected["alert_share"],
            severe_threshold=selected["severe_threshold"],
        )
        for name, w in windows.items()
    }
    alerting = [name for name, r in final.items() if r.alert]
    if alerting:
        raise RuntimeError(f"selected settings alert on clean windows: {alerting}")

    full = final["validation"].drift
    return {
        "scope": "train as reference, validation windows as current; data/holdout/ is never read",
        "evidently_version": evidently.__version__,
        "monitored_columns": MONITORED,
        "methods": full.methods,
        "reference_rows": len(train),
        "windows": {name: len(w) for name, w in windows.items()},
        "sampling": {"rows": SAMPLE_ROWS, "samples": N_SAMPLES, "seed": SEED},
        "rules": {
            "share": (
                "alert count = most columns drifted in any clean window + 1 + "
                f"{HEADROOM_COLUMNS} headroom; eligible if at most a third of columns; "
                "select the smallest eligible threshold; alert share = alert count / columns, "
                "rounded down to 2 decimals"
            ),
            "severe": f"highest clean drift score x {SEVERE_MARGIN}, rounded up to 2 decimals",
            "tolerance": (
                f"worst clean violation share x {TOLERANCE_MARGIN}, rounded up to 0.001, "
                f"at least {MIN_TOLERANCE}"
            ),
        },
        "by_threshold": by_threshold,
        "max_clean_score": {
            "overall": round(max_score[top], 4),
            "column": top,
            "window": max(scores, key=lambda name: scores[name][top]),
            "by_column": {c: round(s, 4) for c, s in max_score.items()},
        },
        "max_clean_violation": {"share": round(worst_share, 6), "at": worst_at},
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
    print(
        f"selected: threshold {chosen['threshold']}, alert share {chosen['alert_share']}, "
        f"severe threshold {chosen['severe_threshold']}, tolerance {chosen['tolerance']}"
    )
    defaults = (DEFAULT_THRESHOLD, DEFAULT_ALERT_SHARE, DEFAULT_SEVERE_THRESHOLD, DEFAULT_TOLERANCE)
    picked = (
        chosen["threshold"],
        chosen["alert_share"],
        chosen["severe_threshold"],
        chosen["tolerance"],
    )
    if picked != defaults:
        print("note: the defaults in drift.py / quality.py differ from the selected values")
    print(f"wrote {RESULTS_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
