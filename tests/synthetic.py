"""A small synthetic dataset shaped like load_design_data(), so tests need no data/ directory.

Values respect the API's input rules (src/serving/schemas.py): real month names, calendar
ranges, 0/1 flags, non-negative counts. Other categories are placeholders ("a", "b", "c").
"""

import json

import numpy as np
import pandas as pd

from src.data.columns import CATEGORICAL_ALL, DEFAULT_FEATURES, TARGET
from src.data.splits import MONTHS


def synthetic_design(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """The 18 default features, the target and `split` (300 train rows, the rest val)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(index=range(n))
    for c in DEFAULT_FEATURES:
        df[c] = rng.choice(["a", "b", "c"], n) if c in CATEGORICAL_ALL else rng.integers(0, 5, n)
    df["hotel"] = rng.choice(["City Hotel", "Resort Hotel"], n)
    df["arrival_date_month"] = rng.choice(list(MONTHS), n)
    df["arrival_date_week_number"] = rng.integers(1, 54, n)
    df["arrival_date_day_of_month"] = rng.integers(1, 29, n)
    df["is_repeated_guest"] = rng.integers(0, 2, n)
    df["lead_time"] = rng.integers(0, 300, n)
    df["adr"] = rng.uniform(40, 200, n)
    df[TARGET] = (rng.uniform(size=n) < 0.2 + df["lead_time"] / 500).astype(int)
    df["split"] = np.where(np.arange(n) < 300, "train", "val")
    return df


def synthetic_bookings(n: int = 20) -> list[dict]:
    """Validation rows as JSON-ready request bodies (plain ints and floats, not numpy types)."""
    rows = synthetic_design().query("split == 'val'")[DEFAULT_FEATURES].head(n)
    return json.loads(rows.to_json(orient="records"))
