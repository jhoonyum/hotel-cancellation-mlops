"""Production check: send bookings through the deployed API and monitor what it scored.

This is the run the syllabus asks for in stage 4 (baseline validation: the clean test set
through the deployed API) and stage 5 (the corrupted test set through the API). For each batch
(the clean data, then each scenario in src/monitoring/corruptions.py):
    1. send       POST /predict_batch in chunks. A 422 lists every rejected row by index, so
                  the rejected rows are counted (with the field that failed) and the rest is
                  sent again and scored
    2. read back  the rows the API scored: from its prediction log when `log_path` is given
                  (the lines appended during this run, PR #10's format), else from the
                  accepted rows themselves
    3. monitor    check_batch (src/monitoring/monitor.py) on the scored rows, against train
Three rules can fire: api_rejected (more than the quality tolerance of rows rejected by the
API's schema), quality, and drift (severe or share). Corruptions the schema stops never reach
the model, so for them the rejection count is the signal.

The test split is read only through `load_holdout(confirm=True)`, from the command line only
with --split test --confirm-holdout. Without them the run uses validation, which works as a
dress rehearsal through the real API.

The output records which model was checked: the champion's registry version, semver, threshold
and MLflow run ID (read from --tracking-uri), after confirming that /health reports the same
version. A run against an API still serving an older champion stops instead of being misfiled.

Usage (with the API running, see the README):
    python -m src.monitoring.production --api http://127.0.0.1:8000             # validation
    python -m src.monitoring.production --api http://127.0.0.1:8000 \\
        --tracking-uri http://127.0.0.1:5000 \\
        --log logs/predictions.jsonl --split test --confirm-holdout              # production
"""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from src.data.columns import DEFAULT_FEATURES
from src.data.splits import HOLDOUT_DIR, REPO_ROOT, load_design_data
from src.monitoring.corruptions import SCENARIOS
from src.monitoring.monitor import check_batch
from src.monitoring.quality import DEFAULT_TOLERANCE, Profile, build_profile
from src.training.registry import MODEL_NAME, current_champion

CHUNK = 1000  # bookings per request; the API accepts up to MAX_BATCH
CLEAN = "clean (control)"


class Client(Protocol):
    """What the check needs from an HTTP client: httpx.Client(base_url=...) or a TestClient."""

    def post(self, url: str, json: Any = None) -> Any: ...


@dataclass
class SendResult:
    """What the API did with one batch."""

    sent: int = 0
    accepted: list[dict] = field(default_factory=list)  # rows as sent, scored by the API
    predictions: list[dict] = field(default_factory=list)  # one per accepted row
    rejected: int = 0
    rejected_fields: Counter = field(default_factory=Counter)  # field -> rejected rows
    semver: str | None = None

    @property
    def rejected_share(self) -> float:
        return self.rejected / self.sent if self.sent else 0.0

    def to_dict(self) -> dict:
        return {
            "sent": self.sent,
            "accepted": len(self.accepted),
            "rejected": self.rejected,
            "rejected_share": round(self.rejected_share, 4),
            "rejected_fields": dict(self.rejected_fields.most_common()),
            "semver": self.semver,
        }


def to_payload(df: pd.DataFrame) -> list[dict]:
    """Rows as JSON-ready request bodies: plain Python values, missing values as None."""

    def clean(v: Any) -> Any:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return v.item() if hasattr(v, "item") else v

    return [{k: clean(v) for k, v in row.items()} for row in df.to_dict(orient="records")]


def rejected_rows(detail: Any) -> dict[int, str]:
    """Row index -> first failing field, from a 422 body of /predict_batch ({} if unreadable)."""
    out: dict[int, str] = {}
    if not isinstance(detail, list):
        return out
    for err in detail:
        loc = err.get("loc", []) if isinstance(err, dict) else []
        if len(loc) >= 3 and loc[:2] == ["body", "bookings"] and isinstance(loc[2], int):
            out.setdefault(loc[2], str(loc[3]) if len(loc) > 3 else "(row)")
    return out


def send(client: Client, df: pd.DataFrame, chunk: int = CHUNK) -> SendResult:
    """Score `df` through /predict_batch; rows the schema rejects are counted, not scored."""
    result = SendResult()
    rows = to_payload(df)
    for start in range(0, len(rows), chunk):
        part = rows[start : start + chunk]
        result.sent += len(part)
        response = client.post("/predict_batch", json={"bookings": part})
        if response.status_code == 422:
            bad = rejected_rows(response.json().get("detail"))
            if not bad:
                raise RuntimeError(f"cannot read the API's 422 response: {response.text[:300]}")
            result.rejected += len(bad)
            result.rejected_fields.update(bad.values())
            part = [r for i, r in enumerate(part) if i not in bad]
            if not part:
                continue
            response = client.post("/predict_batch", json={"bookings": part})
        if response.status_code != 200:
            raise RuntimeError(f"API answered {response.status_code}: {response.text[:300]}")
        body = response.json()
        result.accepted += part
        result.predictions += body["predictions"]
        result.semver = body.get("semver", result.semver)
    return result


def log_size(path: Path | None) -> int:
    """Bytes in the prediction log now (0 if absent), to read only what a run appends."""
    return path.stat().st_size if path is not None and path.exists() else 0


def read_prediction_log(path: Path, offset: int = 0, end: int | None = None) -> pd.DataFrame:
    """Bookings logged by the API (PR #10: one JSON object per line, the booking under
    "booking"), from byte `offset` up to byte `end` (default: the end of the file), with the
    log's ts, semver, probability and label.

    A batch's `log_bytes` from check_one is such a range: read_prediction_log(path, *range)
    returns exactly the lines that batch added, whatever was in the log before the run.
    """
    with Path(path).open("rb") as f:
        f.seek(offset)
        data = f.read() if end is None else f.read(end - offset)
    rows = []
    for line in data.decode().splitlines():
        if line.strip():
            entry = json.loads(line)
            rows.append(entry["booking"] | {f"log_{k}": entry.get(k) for k in
                                           ("ts", "semver", "probability", "label")})
    return pd.DataFrame(rows)


def load_holdout(confirm: bool = False, holdout_dir: Path = HOLDOUT_DIR) -> pd.DataFrame:
    """The test split. Reading it is production validation: refuse unless `confirm` is True."""
    if not confirm:
        raise PermissionError(
            "the test split is read once, at production validation: pass confirm=True "
            "(--confirm-holdout on the command line) when the team has agreed to run it"
        )
    return pd.read_csv(Path(holdout_dir) / "test.csv", parse_dates=["arrival_date"])


def served_model(tracking_uri: str, health: dict, name: str = MODEL_NAME) -> dict:
    """The champion behind the API, with its MLflow run ID, checked against /health.

    Raises LookupError if the registry has no champion, and ValueError if the API serves a
    different version (it loads the champion at startup: restart it after a promotion).
    """
    from mlflow import MlflowClient

    champion = current_champion(MlflowClient(tracking_uri), name)
    if champion is None:
        raise LookupError(f"no champion for {name!r} at {tracking_uri}")
    if str(health.get("version")) != str(champion.version):
        raise ValueError(
            f"the API serves version {health.get('version')} but the champion at "
            f"{tracking_uri} is version {champion.version}: restart the API or fix --tracking-uri"
        )
    return {
        "tracking_uri": tracking_uri,
        "model": name,
        "version": str(champion.version),
        "semver": champion.tags["semver"],
        "threshold": float(champion.tags["threshold"]),
        "run_id": champion.run_id,
    }


def check_one(
    client: Client,
    train: pd.DataFrame,
    batch: pd.DataFrame,
    profile: Profile,
    log_path: Path | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict:
    """Send one batch, read back what was scored, and run the monitor on it."""
    offset = log_size(log_path)
    sent = send(client, batch)
    log_bytes = None
    if log_path is not None:
        log_bytes = [offset, log_size(log_path)]
        scored = read_prediction_log(log_path, *log_bytes) if log_path.exists() else pd.DataFrame()
        source = "prediction log"
        if len(scored) != len(sent.accepted):
            # A failed write still returns the prediction (PR #10 counts it in
            # prediction_log_errors_total); other traffic adds lines. Either way the log is
            # not this batch, so stop rather than monitor the wrong rows.
            raise RuntimeError(
                f"the prediction log gained {len(scored)} lines but the API scored "
                f"{len(sent.accepted)} bookings: check prediction_log_errors_total on /metrics "
                "and that nothing else is sending to the API"
            )
    else:
        scored = pd.DataFrame(sent.accepted)
        source = "accepted rows"

    layers = ["api_rejected"] if sent.rejected_share > tolerance else []
    monitor = None
    if len(scored):
        check = check_batch(train, scored, profile=profile, tolerance=tolerance)
        layers += check.layers
        monitor = check.to_dict()
    return {
        "alert": bool(layers),
        "layers": layers,
        "api": sent.to_dict(),
        "monitored_rows": len(scored),
        "monitored_from": source,
        "log_matches_api": None if log_path is None else True,  # a mismatch stops the check
        "log_bytes": log_bytes,  # [start, end) of this batch's lines in the log, or None
        "monitor": monitor,
    }


def production_check(
    client: Client,
    train: pd.DataFrame,
    current: pd.DataFrame,
    log_path: Path | None = None,
    scenarios: list[str] | None = None,
) -> dict:
    """The clean batch first, then each corruption scenario (default: all)."""
    profile = build_profile(train)
    base = current[DEFAULT_FEATURES].reset_index(drop=True)
    names = list(SCENARIOS) if scenarios is None else scenarios
    results = {CLEAN: {"kind": "control"} | check_one(client, train, base, profile, log_path)}
    for name in names:
        scenario = SCENARIOS[name]
        corrupted = scenario.apply(base)
        results[name] = {"kind": scenario.kind} | check_one(
            client, train, corrupted, profile, log_path
        )
    return results


def main() -> None:
    import httpx  # dev dependency (requirements-dev.txt); the check runs next to the API

    from src.training.train import DEFAULT_TRACKING_URI

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="base URL of the API")
    parser.add_argument("--tracking-uri", default=None,
                        help="the registry the API loads from (default: $MLFLOW_TRACKING_URI, "
                        "then the local mlflow.db)")
    parser.add_argument("--log", type=Path, help="the API's prediction log (PR #10), if any")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--confirm-holdout", action="store_true",
                        help="required with --split test: reads data/holdout/ for the first time")
    parser.add_argument("--clean-only", action="store_true", help="skip the corruption scenarios")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    tracking_uri = (args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
                    or DEFAULT_TRACKING_URI)

    design = load_design_data()
    train = design[design["split"] == "train"]
    if args.split == "test":
        current = load_holdout(confirm=args.confirm_holdout)
    else:
        current = design[design["split"] == "val"]

    with httpx.Client(base_url=args.api, timeout=120) as client:
        health = client.get("/health").json()
        model = served_model(tracking_uri, health, health.get("model", MODEL_NAME))
        results = production_check(
            client, train, current, args.log, scenarios=[] if args.clean_only else None
        )
    out = REPO_ROOT / "docs" / f"production_check_{args.split}.json"
    out.write_text(json.dumps({"api": args.api, "model": model, "split": args.split,
                               "rows": len(current), "results": results}, indent=2) + "\n")
    for name, row in results.items():
        api = row["api"]
        print(f"{'ALERT ' if row['alert'] else 'silent'} {','.join(row['layers']):38s} "
              f"rejected {api['rejected']:>6d}/{api['sent']:<6d} {name}")
    print(f"wrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
