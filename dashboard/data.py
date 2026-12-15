"""Data helpers for the Streamlit dashboard.

Everything here is pure pandas/json -- no Streamlit import -- so the
artifact loading, KPI numbers and PSI table the dashboard renders can
be unit-tested without launching the app. dashboard/app.py is then
only layout and widgets.
"""

from __future__ import annotations

import json
import os

import pandas as pd

FEATURES = ["temp_c", "humidity", "battery_v", "signal_dbm", "uptime_hrs"]

# PSI heatmap bands, matching src/metrics.py: > 0.25 major drift,
# 0.1-0.25 small shift.
PSI_MAJOR = 0.25
PSI_SMALL = 0.1


def load_artifacts(art_dir: str) -> tuple[pd.DataFrame, dict, list]:
    """Read (batch_metrics, baseline_metrics, alerts) from art_dir.

    Raises FileNotFoundError if the demo has not been run yet; the
    dashboard turns that into its "run run_demo.py first" message.
    """
    metrics = pd.read_csv(os.path.join(art_dir, "batch_metrics.csv"))
    with open(os.path.join(art_dir, "baseline_metrics.json")) as f:
        baseline = json.load(f)
    with open(os.path.join(art_dir, "alerts.json")) as f:
        alerts = json.load(f)
    return metrics, baseline, alerts


def build_alert_map(alerts: list) -> dict:
    """{batch_id: [alert, ...]} from the alerts.json list shape."""
    return {a["batch"]: a["alerts"] for a in alerts}


def kpi_summary(metrics: pd.DataFrame, baseline: dict,
                alert_map: dict) -> dict:
    """The four numbers in the dashboard's KPI row."""
    return {
        "baseline_accuracy": float(baseline["accuracy"]),
        "latest_accuracy": float(metrics["accuracy"].iloc[-1]),
        "alert_batches": len(alert_map),
        "total_batches": len(metrics),
        "worst_max_psi_batch": int(
            metrics.loc[metrics["max_psi"].idxmax(), "batch"]
        ),
    }


def psi_table(metrics: pd.DataFrame,
              features: list[str] = FEATURES) -> pd.DataFrame:
    """PSI per feature per batch, indexed by batch, feature-named."""
    psi_cols = [f"psi_{f}" for f in features]
    table = metrics.set_index("batch")[psi_cols].copy()
    table.columns = list(features)
    return table


def psi_cell_color(value: float) -> str:
    """Heatmap cell style for one PSI value (red major, amber small)."""
    if value > PSI_MAJOR:
        return "background-color: #ffb3b3"
    if value > PSI_SMALL:
        return "background-color: #ffe0b3"
    return ""
