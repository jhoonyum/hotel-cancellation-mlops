"""Input quality checks: does a batch still look like the data the model was trained on?

Drift scores compare distributions and can miss or crash on broken input: Evidently skips
missing values, raises on text in a numeric column, and a share-of-columns alert ignores one
broken column. These checks compare every monitored column with a profile learned from the
reference data (train):
    missing_column    the column is absent
    wrong_type        a numeric column holds non-numeric values
    out_of_range      numeric values below the reference minimum or above its maximum
    unseen_category   categorical values never seen in the reference
    missing_values    more missing values than in the reference
A column fails a share-based check when the share of offending rows exceeds `tolerance`
(calibrated on clean validation data by src/monitoring/calibrate.py). Missing columns and
wrong types always fail.

Usage:
    profile = build_profile(train_df)
    result = quality_check(batch_df, profile)
    result.alert, result.issues
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.data.columns import CATEGORICAL_ALL, NUMERIC_ALL
from src.monitoring.drift import MONITORED

# Calibrated on clean validation windows (docs/stress_test.md): a check fails when more
# than 0.2% of a batch's rows break it. The worst clean window has 0.02% (one negative adr in
# March); five times that, rounded up to 0.1%, gives 0.2%.
DEFAULT_TOLERANCE = 0.002

# Issues that leave a column unusable for drift scoring.
BLOCKING = {"missing_column", "wrong_type"}


@dataclass(frozen=True)
class Profile:
    """What the reference data looks like, column by column."""

    ranges: dict[str, tuple[float, float]]  # numeric column -> (min, max)
    categories: dict[str, frozenset[str]]  # categorical column -> values seen
    missing: dict[str, float]  # column -> share of missing values
    rows: int

    def to_dict(self) -> dict:
        return {
            "rows": self.rows,
            "ranges": {c: [float(lo), float(hi)] for c, (lo, hi) in self.ranges.items()},
            "categories": {c: sorted(v) for c, v in self.categories.items()},
            "missing": {c: round(s, 6) for c, s in self.missing.items()},
        }


@dataclass(frozen=True)
class Issue:
    """One failed check on one column."""

    column: str
    check: str
    share: float  # share of rows that break the check (1.0 for missing columns and types)
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "column": self.column,
            "check": self.check,
            "share": round(self.share, 4),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class QualityResult:
    """Outcome of the quality checks on one batch."""

    issues: list[Issue]
    tolerance: float
    rows: int
    shares: dict[str, dict[str, float]] = field(default_factory=dict)  # column -> check -> share

    @property
    def alert(self) -> bool:
        return bool(self.issues)

    @property
    def blocking_columns(self) -> list[str]:
        """Columns that cannot be scored for drift (absent, wrong type, or all missing)."""
        return sorted(
            {
                i.column
                for i in self.issues
                if i.check in BLOCKING or (i.check == "missing_values" and i.share == 1.0)
            }
        )

    def to_dict(self) -> dict:
        return {
            "rows": self.rows,
            "tolerance": self.tolerance,
            "alert": self.alert,
            "issues": [i.to_dict() for i in self.issues],
            "blocking_columns": self.blocking_columns,
        }


def build_profile(reference: pd.DataFrame, columns: list[str] | None = None) -> Profile:
    """Learn ranges, categories and missing-value shares from the reference data."""
    cols = list(MONITORED if columns is None else columns)
    ranges, categories = {}, {}
    for c in cols:
        if c in NUMERIC_ALL:
            ranges[c] = (float(reference[c].min()), float(reference[c].max()))
        elif c in CATEGORICAL_ALL:
            categories[c] = frozenset(reference[c].dropna().astype(str))
        else:
            raise ValueError(f"column {c!r} is not in the numeric or categorical lists")
    missing = {c: float(reference[c].isna().mean()) for c in cols}
    return Profile(ranges=ranges, categories=categories, missing=missing, rows=len(reference))


def violation_shares(current: pd.DataFrame, profile: Profile) -> dict[str, dict[str, float]]:
    """Share of rows breaking each check, per column (columns absent or mistyped are skipped)."""
    out: dict[str, dict[str, float]] = {}
    for c in [*profile.ranges, *profile.categories]:
        if c not in current.columns or current.empty:
            continue
        values = current[c]
        present = values.notna()
        shares = {"missing_values": float((~present).mean())}
        if c in profile.ranges:
            if not pd.api.types.is_numeric_dtype(values):
                continue
            lo, hi = profile.ranges[c]
            shares["out_of_range"] = float((present & ((values < lo) | (values > hi))).mean())
        else:
            seen = values.astype(str).isin(profile.categories[c])
            shares["unseen_category"] = float((present & ~seen).mean())
        out[c] = shares
    return out


def quality_check(
    current: pd.DataFrame, profile: Profile, tolerance: float = DEFAULT_TOLERANCE
) -> QualityResult:
    """Check every profiled column of `current`; a share-based check fails above `tolerance`."""
    if not 0 <= tolerance < 1:
        raise ValueError(f"tolerance must be in [0, 1), got {tolerance}")
    if current.empty:
        raise ValueError("current data has no rows")
    issues = []
    for c in [*profile.ranges, *profile.categories]:
        if c not in current.columns:
            issues.append(Issue(c, "missing_column", 1.0, "column absent"))
        elif c in profile.ranges and not pd.api.types.is_numeric_dtype(current[c]):
            issues.append(Issue(c, "wrong_type", 1.0, f"dtype {current[c].dtype}, expected numeric"))

    shares = violation_shares(current, profile)
    for c, by_check in shares.items():
        for check, share in by_check.items():
            # Missing values are compared with the reference rate; the others start from zero.
            excess = share - profile.missing[c] if check == "missing_values" else share
            if excess > tolerance:
                issues.append(Issue(c, check, share, detail_for(current[c], check, profile, c)))
    return QualityResult(issues=issues, tolerance=tolerance, rows=len(current), shares=shares)


def detail_for(values: pd.Series, check: str, profile: Profile, column: str) -> str:
    """A short human-readable hint for an issue (a few offending values or the range)."""
    if check == "out_of_range":
        lo, hi = profile.ranges[column]
        return f"reference range [{lo:g}, {hi:g}], batch range [{values.min():g}, {values.max():g}]"
    if check == "unseen_category":
        unseen = values.dropna().astype(str)
        unseen = unseen[~unseen.isin(profile.categories[column])].unique()[:3]
        return "e.g. " + ", ".join(repr(v) for v in unseen)
    return f"reference missing share {profile.missing[column]:.4f}"
