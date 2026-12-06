"""One monitoring check for a batch of bookings: input quality first, then data drift.

    quality   src/monitoring/quality.py: schema, types, ranges, categories, missing values
    drift     src/monitoring/drift.py: Evidently drift scores, share rule and severe rule

Drift runs only when every monitored column can be scored. A batch with a missing column, a
numeric column sent as text, or an empty column would make Evidently fail, so drift is skipped
and the quality issues alone raise the alert. The batch alerts when either layer alerts.

Usage:
    from src.monitoring.monitor import check_batch
    result = check_batch(train_df, batch_df)
    result.alert, result.layers, result.to_dict()
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.monitoring.drift import (
    DEFAULT_ALERT_SHARE,
    DEFAULT_SEVERE_THRESHOLD,
    DEFAULT_THRESHOLD,
    DriftResult,
    drift_report,
)
from src.monitoring.quality import (
    DEFAULT_TOLERANCE,
    Profile,
    QualityResult,
    build_profile,
    quality_check,
)


@dataclass(frozen=True)
class BatchCheck:
    """Quality result, drift result (None when drift was skipped) and the overall alert."""

    quality: QualityResult
    drift: DriftResult | None

    @property
    def drift_skipped(self) -> bool:
        return self.drift is None

    @property
    def layers(self) -> list[str]:
        """Which rules fired: quality, drift_severe, drift_share."""
        fired = ["quality"] if self.quality.alert else []
        if self.drift is not None:
            fired += ["drift_severe"] if self.drift.severe_columns else []
            fired += ["drift_share"] if self.drift.share_alert else []
        return fired

    @property
    def alert(self) -> bool:
        return bool(self.layers)

    def to_dict(self) -> dict:
        return {
            "alert": self.alert,
            "layers": self.layers,
            "drift_skipped": self.drift_skipped,
            "quality": self.quality.to_dict(),
            "drift": None if self.drift is None else self.drift.to_dict(),
        }


def check_batch(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    profile: Profile | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
    threshold: float = DEFAULT_THRESHOLD,
    alert_share: float = DEFAULT_ALERT_SHARE,
    severe_threshold: float = DEFAULT_SEVERE_THRESHOLD,
) -> BatchCheck:
    """Run the quality checks, then drift if every column can be scored."""
    profile = build_profile(reference) if profile is None else profile
    quality = quality_check(current, profile, tolerance)
    if quality.blocking_columns:
        return BatchCheck(quality=quality, drift=None)
    drift = drift_report(reference, current, threshold, alert_share, severe_threshold)
    return BatchCheck(quality=quality, drift=drift)
