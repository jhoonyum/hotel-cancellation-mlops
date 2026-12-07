"""Data checks that run before training (flows/training_flow.py).

Two kinds of check, following docs/eda_findings.md (sections 2 and 8):
    schema   stops the pipeline   a missing column, a non-numeric numeric column, or a target
                                  that is not 0/1: training would fail or change meaning
    quality  flagged and counted  values that are valid but suspicious (a negative price, a
                                  booking with no guests, ...). They also occur in the clean
                                  data, so the rows are kept: training data stays exactly as
                                  split, and results stay comparable with the stage 1 baseline

Run on train + validation only (load_design_data); the holdout is never checked here.
"""

from __future__ import annotations

import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.data.columns import DEFAULT_FEATURES, NUMERIC_ALL, TARGET

# Columns added by the split code, not part of the raw file.
DERIVED = ("split", "arrival_date")


def check_schema(df: pd.DataFrame, features: list[str] = DEFAULT_FEATURES) -> None:
    """Raise ValueError listing every problem that makes the data unusable for training."""
    problems = []
    missing = [c for c in [*features, TARGET] if c not in df.columns]
    if missing:
        problems.append(f"missing columns: {missing}")
    not_numeric = [
        c for c in features if c in NUMERIC_ALL and c in df and not is_numeric_dtype(df[c])
    ]
    if not_numeric:
        problems.append(f"numeric columns with non-numeric values: {not_numeric}")
    if TARGET in df and not set(df[TARGET].dropna().unique()) <= {0, 1}:
        problems.append(f"{TARGET} has values other than 0 and 1")
    if TARGET in df and df[TARGET].isna().any():
        problems.append(f"{TARGET} has missing values")
    if problems:
        raise ValueError("data fails the schema check: " + "; ".join(problems))


def quality_counts(df: pd.DataFrame) -> dict[str, int]:
    """Count suspicious but valid rows. Same definitions as the EDA (src/eda/run_eda.py)."""
    raw = [c for c in df.columns if c not in DERIVED]
    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    return {
        "rows": len(df),
        "duplicate_rows": int(df.duplicated(subset=raw).sum()),  # after the first copy
        "adr_negative": int((df["adr"] < 0).sum()),
        "adr_zero": int((df["adr"] == 0).sum()),
        "adr_at_least_1000": int((df["adr"] >= 1000).sum()),
        "no_guests": int((guests == 0).sum()),
        "zero_nights": int((nights == 0).sum()),
        "children_missing": int(df["children"].isna().sum()),
        "meal_undefined": int((df["meal"] == "Undefined").sum()),
        "market_segment_undefined": int((df["market_segment"] == "Undefined").sum()),
        "distribution_channel_undefined": int((df["distribution_channel"] == "Undefined").sum()),
    }
