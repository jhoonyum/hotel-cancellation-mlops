"""Offline data drift report: compare a current window of bookings with a reference window.

Runs Evidently's data drift preset on the model inputs (DEFAULT_FEATURES) without the calendar
columns, whose distribution differs between any two time windows by design (docs/eda_findings.md,
section 6). A column counts as drifted when its drift score is at or above `threshold`. The
report alerts when either
    the share of drifted columns is at or above `alert_share`    (broad shift), or
    any single column scores at or above `severe_threshold`      (one column broken)
The second rule exists because a corrupted feed usually breaks one or two columns, which the
share rule alone never catches (docs/stress_test.md).

Drift methods are pinned per column, so a threshold means the same thing at every window size.
Left to its defaults, Evidently scores large windows (over 1,000 rows) with distances (larger =
more different, drifted at 0.1 or more) but small windows with p-values (smaller = more
different, drifted below 0.05), which would silently invert the threshold. The pinned methods
are the ones Evidently picks for large windows, so scores match the EDA drift study:
    Wasserstein distance (normed)   numeric columns with more than 5 distinct reference values
    Jensen-Shannon distance         categorical columns and the other numeric columns

The default threshold, alert share and severe threshold come from src/monitoring/calibrate.py
(docs/drift_calibration.json, explained in docs/drift_monitoring.md).

Usage:
    from src.monitoring.drift import drift_report
    result = drift_report(reference_df, current_df)
    result.alert, result.drifted_columns, result.severe_columns, result.scores
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from src.data.columns import CALENDAR, CATEGORICAL_ALL, DEFAULT_FEATURES, NUMERIC_ALL

# The 15 monitored columns: model inputs without arrival-date parts.
MONITORED = [c for c in DEFAULT_FEATURES if c not in CALENDAR]

NUMERIC_METHOD = "wasserstein"
CATEGORICAL_METHOD = "jensenshannon"
# Evidently treats a numeric column with this many distinct values or fewer as categorical.
MAX_CATEGORIES = 5

# Calibrated on clean validation windows (docs/drift_monitoring.md): a column drifts at a
# score of 0.2 or more; alert when at least 33% of columns drift (5 of the 15 monitored), or
# when one column scores 0.75 or more (1.5 times the highest score on any clean window).
DEFAULT_THRESHOLD = 0.2
DEFAULT_ALERT_SHARE = 0.33
DEFAULT_SEVERE_THRESHOLD = 0.75


@dataclass(frozen=True)
class DriftResult:
    """Outcome of one drift report."""

    scores: dict[str, float]  # column -> drift score (distance; larger = more different)
    methods: dict[str, str]  # column -> drift method Evidently used
    drifted_columns: list[str]  # columns with score >= threshold, highest score first
    severe_columns: list[str]  # columns with score >= severe_threshold, highest score first
    share_drifted: float  # len(drifted_columns) / number of monitored columns
    threshold: float
    alert_share: float
    severe_threshold: float
    reference_rows: int
    current_rows: int

    @property
    def share_alert(self) -> bool:
        """True when the share of drifted columns reaches the alert share."""
        return self.share_drifted >= self.alert_share

    @property
    def alert(self) -> bool:
        """True on a broad shift (share rule) or on any severely drifted column."""
        return self.share_alert or bool(self.severe_columns)

    def to_dict(self) -> dict:
        """JSON-ready summary (scores rounded to 4 decimals)."""
        return {
            "reference_rows": self.reference_rows,
            "current_rows": self.current_rows,
            "threshold": self.threshold,
            "alert_share": self.alert_share,
            "severe_threshold": self.severe_threshold,
            "columns": len(self.scores),
            "drifted": len(self.drifted_columns),
            "share_drifted": round(self.share_drifted, 4),
            "share_alert": self.share_alert,
            "alert": self.alert,
            "drifted_columns": self.drifted_columns,
            "severe_columns": self.severe_columns,
            "scores": {c: round(s, 4) for c, s in self.scores.items()},
            "methods": self.methods,
        }


def drift_methods(reference: pd.DataFrame, columns: list[str]) -> dict[str, str]:
    """Pick each column's distance method from its type and the reference data."""
    methods = {}
    for c in columns:
        if c in NUMERIC_ALL and reference[c].nunique() > MAX_CATEGORIES:
            methods[c] = NUMERIC_METHOD
        elif c in NUMERIC_ALL or c in CATEGORICAL_ALL:
            methods[c] = CATEGORICAL_METHOD
        else:
            raise ValueError(f"column {c!r} is not in the numeric or categorical lists")
    return methods


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
    alert_share: float = DEFAULT_ALERT_SHARE,
    severe_threshold: float = DEFAULT_SEVERE_THRESHOLD,
    columns: list[str] | None = None,
) -> DriftResult:
    """Run Evidently's data drift preset on `columns` (default: MONITORED) and summarize it.

    `threshold` is the per-column drift score at or above which a column counts as drifted;
    `alert_share` is the share of drifted columns at or above which the report alerts;
    `severe_threshold` is the score at or above which one column alone raises the alert
    (pass math.inf to turn that rule off).
    """
    cols = list(MONITORED if columns is None else columns)
    if not cols:
        raise ValueError("no columns to monitor")
    if not threshold > 0:
        raise ValueError(f"threshold must be positive, got {threshold}")
    if not 0 < alert_share <= 1:
        raise ValueError(f"alert_share must be in (0, 1], got {alert_share}")
    if not severe_threshold >= threshold:
        raise ValueError(
            f"severe_threshold ({severe_threshold}) must be at least threshold ({threshold})"
        )
    for name, df in (("reference", reference), ("current", current)):
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"{name} data is missing columns: {missing}")
        if df.empty:
            raise ValueError(f"{name} data has no rows")

    methods = drift_methods(reference, cols)
    definition = DataDefinition(
        numerical_columns=[c for c in cols if c in NUMERIC_ALL],
        categorical_columns=[c for c in cols if c in CATEGORICAL_ALL],
    )
    preset = DataDriftPreset(columns=cols, per_column_method=methods, threshold=threshold)
    snapshot = Report([preset]).run(
        current_data=Dataset.from_pandas(
            current[cols].reset_index(drop=True), data_definition=definition
        ),
        reference_data=Dataset.from_pandas(
            reference[cols].reset_index(drop=True), data_definition=definition
        ),
    )

    count = None
    scores: dict[str, float] = {}
    used: dict[str, str] = {}
    for metric in snapshot.dict()["metrics"]:
        kind = metric["config"]["type"].split(":")[-1]
        if kind == "DriftedColumnsCount":
            count = int(metric["value"]["count"])
        elif kind == "ValueDrift":
            column = metric["config"]["column"]
            scores[column] = float(metric["value"])
            used[column] = metric["config"]["method"]
    # Recompute "drifted" from the scores and check it against Evidently's own count, so a
    # change in Evidently's defaults or output format fails loudly instead of misreporting.
    drifted = sorted((c for c in scores if scores[c] >= threshold), key=lambda c: -scores[c])
    if count is None or set(scores) != set(cols) or len(drifted) != count:
        raise RuntimeError(
            f"cannot reconcile Evidently output: count={count} recomputed={len(drifted)} "
            f"scored={sorted(scores)} columns={sorted(cols)}"
        )
    return DriftResult(
        scores={c: scores[c] for c in cols},
        methods={c: used[c] for c in cols},
        drifted_columns=drifted,
        severe_columns=[c for c in drifted if scores[c] >= severe_threshold],
        share_drifted=len(drifted) / len(cols),
        threshold=threshold,
        alert_share=alert_share,
        severe_threshold=severe_threshold,
        reference_rows=len(reference),
        current_rows=len(current),
    )
