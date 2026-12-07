"""Prometheus and Grafana files under docker/: they parse, agree with each other, and query only
metrics the API exposes. No Prometheus, Grafana or Docker needed."""

import json
import re

import pytest
import yaml

from src.data.splits import REPO_ROOT

DOCKER = REPO_ROOT / "docker"
ALERTS = DOCKER / "prometheus" / "alerts.yml"
DASHBOARD = DOCKER / "grafana" / "dashboards" / "hotel-api.json"

# The API's metrics (src/serving/observability.py in PR #10), plus Prometheus' own `up`.
# Histograms are queried through their _bucket, _sum and _count series.
COUNTERS = {
    "api_requests_total",
    "api_rejected_requests_total",
    "predictions_total",
    "unseen_category_total",
    "prediction_log_errors_total",
}
HISTOGRAMS = {"api_request_seconds", "prediction_probability"}
KNOWN = (
    COUNTERS
    | {f"{h}_{s}" for h in HISTOGRAMS for s in ("bucket", "sum", "count")}
    | {"up"}
)


def metric_names(expr: str) -> set[str]:
    """Series names in a PromQL expression: identifiers followed by a selector or a range."""
    return set(re.findall(r"\b([a-zA-Z_:][a-zA-Z0-9_:]*)\s*[{\[]", expr))


def rules() -> list[dict]:
    return [r for g in yaml.safe_load(ALERTS.read_text())["groups"] for r in g["rules"]]


def dashboard() -> dict:
    return json.loads(DASHBOARD.read_text())


def test_metric_names_are_found_in_expressions():
    expr = 'sum(rate(api_requests_total{status=~"5.."}[5m])) / up{job="api"}'
    assert metric_names(expr) == {"api_requests_total", "up"}


def test_prometheus_config_scrapes_the_api_and_loads_the_rules():
    config = yaml.safe_load((DOCKER / "prometheus" / "prometheus.yml").read_text())
    assert config["rule_files"] == ["/etc/prometheus/alerts.yml"]
    (job,) = config["scrape_configs"]
    assert job["job_name"] == "api" and job["metrics_path"] == "/metrics"


@pytest.mark.parametrize("rule", rules(), ids=lambda r: r["alert"])
def test_every_alert_rule_is_complete(rule):
    assert set(rule) >= {"alert", "expr", "for", "labels", "annotations"}
    assert rule["labels"]["severity"] in {"warning", "critical"}
    assert rule["annotations"]["summary"]
    assert re.fullmatch(r"\d+[smh]", rule["for"])


def test_alerts_query_only_metrics_the_api_exposes():
    used = set().union(*(metric_names(r["expr"]) for r in rules()))
    assert used and used <= KNOWN, used - KNOWN


def test_alert_names_are_unique():
    names = [r["alert"] for r in rules()]
    assert len(names) == len(set(names))


def test_dashboard_panels_use_the_provisioned_data_source():
    source = yaml.safe_load(
        (DOCKER / "grafana" / "provisioning" / "datasources" / "prometheus.yml").read_text()
    )["datasources"][0]
    for panel in dashboard()["panels"]:
        assert panel["datasource"]["uid"] == source["uid"]
        assert all(t["datasource"]["uid"] == source["uid"] for t in panel["targets"])


def test_dashboard_queries_only_metrics_the_api_exposes():
    exprs = [t["expr"] for p in dashboard()["panels"] for t in p["targets"]]
    used = set().union(*(metric_names(e) for e in exprs))
    assert used <= KNOWN, used - KNOWN
    # Every API metric has a panel.
    covered = {u.removesuffix("_bucket") for u in used}
    assert COUNTERS | HISTOGRAMS <= covered


def test_dashboard_layout_has_no_overlaps():
    cells = set()
    for panel in dashboard()["panels"]:
        g = panel["gridPos"]
        assert g["x"] + g["w"] <= 24
        mine = {(x, y) for x in range(g["x"], g["x"] + g["w"]) for y in range(g["y"], g["y"] + g["h"])}
        assert not cells & mine, panel["title"]
        cells |= mine


def test_dashboard_ids_are_unique_and_every_panel_explains_itself():
    panels = dashboard()["panels"]
    assert len({p["id"] for p in panels}) == len(panels)
    assert all(p["description"] for p in panels)
