"""Corrupt a batch of bookings the ways a broken feed would, for the stage 5 stress test.

The syllabus asks for out-of-bounds values, swapped columns and schema changes; missing values
and unseen categories are added because they are common in real feeds and Evidently handles
them silently (missing values are skipped) or not at all (empty columns raise). Every function
returns a corrupted copy and leaves its input unchanged. Functions with a `fraction` corrupt a
seeded random share of rows.

SCENARIOS lists the cases src/monitoring/simulate.py runs. Each one breaks one or two columns,
as a single faulty upstream field or mapping would.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd


def _rows(df: pd.DataFrame, fraction: float, seed: int) -> np.ndarray:
    """Boolean mask selecting a seeded random `fraction` of rows (at least one row)."""
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(df), dtype=bool)
    mask[rng.choice(len(df), size=max(1, round(fraction * len(df))), replace=False)] = True
    return mask


def scale(df: pd.DataFrame, column: str, factor: float, fraction: float = 1.0, seed: int = 0):
    """Multiply a numeric column by `factor` (a unit error: cents for euros, hours for days)."""
    out = df.copy()
    mask = _rows(out, fraction, seed)
    out[column] = out[column].astype(float)
    out.loc[mask, column] = out.loc[mask, column] * factor
    return out


def negate(df: pd.DataFrame, column: str, fraction: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """Flip the sign of a numeric column (impossible for counts)."""
    return scale(df, column, -1.0, fraction, seed)


def swap(df: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Exchange the values of two columns (a field mapping mix-up)."""
    out = df.copy()
    out[a], out[b] = df[b].to_numpy(), df[a].to_numpy()
    return out


def drop(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Remove a column (an upstream schema change)."""
    return df.drop(columns=column)


def rename(df: pd.DataFrame, column: str, new: str) -> pd.DataFrame:
    """Rename a column (an upstream schema change)."""
    return df.rename(columns={column: new})


def as_text(df: pd.DataFrame, column: str, suffix: str = "") -> pd.DataFrame:
    """Send a numeric column as text, optionally with a unit ("12 days")."""
    out = df.copy()
    out[column] = out[column].astype(str) + suffix
    return out


def relabel(
    df: pd.DataFrame, column: str, value: str, fraction: float = 1.0, seed: int = 0
) -> pd.DataFrame:
    """Replace a share of a categorical column with a code the reference never used."""
    out = df.copy()
    out[column] = out[column].astype(object)
    out.loc[_rows(out, fraction, seed), column] = value
    return out


def upper_case(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Upper-case a categorical column (an encoding change: "City Hotel" -> "CITY HOTEL")."""
    out = df.copy()
    out[column] = out[column].str.upper()
    return out


def blank(df: pd.DataFrame, column: str, fraction: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """Set a share of a column to missing."""
    out = df.copy()
    if not pd.api.types.is_numeric_dtype(out[column]):
        out[column] = out[column].astype(object)
    else:
        out[column] = out[column].astype(float)
    out.loc[_rows(out, fraction, seed), column] = np.nan
    return out


@dataclass(frozen=True)
class Scenario:
    """One corruption: syllabus category, what it does, and how to apply it."""

    kind: str
    description: str
    apply: Callable[[pd.DataFrame], pd.DataFrame]


OOB, SWAP, SCHEMA = "out of bounds", "swapped columns", "schema change"
WEEK = ("stays_in_weekend_nights", "stays_in_week_nights")
CHANNEL = ("market_segment", "distribution_channel")

SCENARIOS: dict[str, Scenario] = {
    s.description: s
    for s in [
        Scenario(OOB, "adr in cents (x100), 5% of rows", lambda d: scale(d, "adr", 100, 0.05)),
        Scenario(OOB, "adr in cents (x100), all rows", lambda d: scale(d, "adr", 100)),
        Scenario(OOB, "lead_time in hours (x24), all rows", lambda d: scale(d, "lead_time", 24)),
        Scenario(OOB, "negative adults, 5% of rows", lambda d: negate(d, "adults", 0.05)),
        Scenario(SWAP, "swap weekend and week nights", lambda d: swap(d, *WEEK)),
        Scenario(SWAP, "swap lead_time and adr", lambda d: swap(d, "lead_time", "adr")),
        Scenario(SWAP, "swap market_segment and distribution_channel", lambda d: swap(d, *CHANNEL)),
        Scenario(SWAP, "swap adults and children", lambda d: swap(d, "adults", "children")),
        Scenario(SCHEMA, "adr column dropped", lambda d: drop(d, "adr")),
        Scenario(
            SCHEMA, "lead_time renamed to leadTime", lambda d: rename(d, "lead_time", "leadTime")
        ),
        Scenario(
            SCHEMA, "lead_time sent as text ('12 days')", lambda d: as_text(d, "lead_time", " days")
        ),
        Scenario(SCHEMA, "hotel names upper-case", lambda d: upper_case(d, "hotel")),
        Scenario(
            "unseen category", "unknown meal code, 5% of rows", lambda d: relabel(d, "meal", "XX", 0.05)
        ),
        Scenario(
            "missing values", "lead_time missing, 20% of rows", lambda d: blank(d, "lead_time", 0.2)
        ),
        Scenario(
            "missing values", "customer_type missing, all rows", lambda d: blank(d, "customer_type")
        ),
    ]
}
