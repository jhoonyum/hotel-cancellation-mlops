"""A small synthetic dataset shaped like load_design_data(), so tests need no data/ directory."""

import numpy as np
import pandas as pd

from src.data.columns import CATEGORICAL_ALL, DEFAULT_FEATURES, TARGET


def synthetic_design(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """The 18 default features, the target and `split` (300 train rows, the rest val)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(index=range(n))
    for c in DEFAULT_FEATURES:
        df[c] = rng.choice(["a", "b", "c"], n) if c in CATEGORICAL_ALL else rng.integers(0, 5, n)
    df["lead_time"] = rng.integers(0, 300, n)
    df["adr"] = rng.uniform(40, 200, n)
    df[TARGET] = (rng.uniform(size=n) < 0.2 + df["lead_time"] / 500).astype(int)
    df["split"] = np.where(np.arange(n) < 300, "train", "val")
    return df
