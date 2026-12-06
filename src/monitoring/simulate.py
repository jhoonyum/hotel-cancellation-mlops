"""Stress test, offline dry run: corrupt validation data and record which monitoring rule fires.

Each scenario in src/monitoring/corruptions.py is applied to the validation quarter and checked
against train with the calibrated monitor (src/monitoring/monitor.py). The clean validation
quarter runs first as a control and must stay silent. Results go to docs/stress_test_results.json
and docs/figures/fig8_stress_test.png; the findings are in docs/stress_test.md.

This is the dry run on validation data. The syllabus stress test corrupts the test split and
sends it to the deployed API; that run happens at the production validation stage, once the
API is merged. data/holdout/ is never read here.

Usage:
    python -m src.monitoring.simulate      # about 1 min
"""

from __future__ import annotations

import json
import warnings

import matplotlib.pyplot as plt
import pandas as pd

from src.data.splits import REPO_ROOT, load_design_data
from src.eda.run_eda import BLUE, INK2, MUTED, ORANGE, save, style
from src.monitoring.corruptions import SCENARIOS
from src.monitoring.monitor import check_batch
from src.monitoring.quality import build_profile

RESULTS_PATH = REPO_ROOT / "docs" / "stress_test_results.json"
LAYERS = ("quality", "drift_severe", "drift_share")
CONTROL = "clean validation (control)"


def run(df: pd.DataFrame) -> dict:
    """Check the clean control and every scenario; fail if the control alerts."""
    if set(df["split"]) != {"train", "val"}:
        found = sorted(set(df["split"]))
        raise ValueError(f"the dry run uses train and validation only, got splits {found}")
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    profile = build_profile(train)

    batches = {CONTROL: ("control", val)} | {
        name: (s.kind, s.apply(val)) for name, s in SCENARIOS.items()
    }
    results = {}
    for name, (kind, batch) in batches.items():
        check = check_batch(train, batch, profile=profile)
        drift = check.drift
        results[name] = {
            "kind": kind,
            "alert": check.alert,
            "layers": check.layers,
            "drift_skipped": check.drift_skipped,
            "quality_issues": [i.to_dict() for i in check.quality.issues],
            "severe_columns": [] if drift is None else drift.severe_columns,
            "drifted_columns": [] if drift is None else drift.drifted_columns,
            "share_drifted": None if drift is None else round(drift.share_drifted, 4),
            "top_scores": {} if drift is None else {
                c: round(drift.scores[c], 3) for c in drift.drifted_columns[:3]
            },
        }
    if results[CONTROL]["alert"]:
        raise RuntimeError(f"the clean control alerts: {results[CONTROL]['layers']}")
    return results


def figure(results: dict) -> None:
    """One row per scenario, one column per rule: filled = fired, x = drift skipped."""
    style()
    names = list(results)
    fig, ax = plt.subplots(figsize=(8.6, 0.36 * len(names) + 1.3))
    for y, name in enumerate(names):
        row = results[name]
        for x, layer in enumerate(LAYERS):
            if layer != "quality" and row["drift_skipped"]:
                ax.plot(x, y, "x", color=MUTED, ms=7, mew=1.5)
            elif layer in row["layers"]:
                ax.plot(x, y, "o", color=ORANGE, ms=11)
            else:
                ax.plot(x, y, "o", mfc="none", mec=MUTED, ms=11, mew=1.2)
        ax.text(len(LAYERS) - 0.45, y, "ALERT" if row["alert"] else "silent", va="center",
                color=ORANGE if row["alert"] else BLUE, fontsize=9, fontweight="bold")
    ax.set_yticks(range(len(names)), [f"{n}  [{results[n]['kind']}]" for n in names], fontsize=8.5)
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(LAYERS)), ["input\nquality", "drift: one column\n>= severe (0.75)",
                                       "drift: share of\ncolumns >= 33%"], fontsize=8.5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(LAYERS) + 0.05)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.spines["bottom"].set_visible(False)
    ax.grid(False)
    ax.set_title("Which monitoring rule fires on each corruption (validation dry run)", pad=34)
    ax.text(-0.5, len(names) + 0.1, "filled = rule fired    open = rule silent    "
            "x = drift skipped (schema broken)", color=INK2, fontsize=8, va="top")
    save(fig, "fig8_stress_test.png")


def main() -> None:
    warnings.filterwarnings("ignore")
    results = run(load_design_data())
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    figure(results)
    for name, row in results.items():
        print(f"{'ALERT ' if row['alert'] else 'silent'} {','.join(row['layers']):34s} {name}")
    print(f"wrote {RESULTS_PATH.relative_to(REPO_ROOT)} and fig8_stress_test.png")


if __name__ == "__main__":
    main()
