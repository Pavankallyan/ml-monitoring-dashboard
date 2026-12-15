"""Unit tests for dashboard/data.py -- the dashboard's pure helpers.

These cover what dashboard/app.py renders (KPIs, PSI heatmap table,
alert map) without importing Streamlit, plus a check that the
dashboard's feature list cannot drift from the generator's.
"""

import json
import os

import pandas as pd
import pytest

from dashboard.data import (
    FEATURES,
    build_alert_map,
    kpi_summary,
    load_artifacts,
    psi_cell_color,
    psi_table,
)
from src.make_data import FEATURES as GENERATOR_FEATURES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "artifacts")


def _metrics():
    return pd.DataFrame(
        {
            "batch": [1, 2, 3],
            "accuracy": [0.90, 0.80, 0.70],
            "max_psi": [0.05, 0.60, 0.60],
            "psi_temp_c": [0.01, 0.60, 0.20],
            "psi_humidity": [0.02, 0.03, 0.04],
            "psi_battery_v": [0.05, 0.40, 0.60],
            "psi_signal_dbm": [0.01, 0.02, 0.03],
            "psi_uptime_hrs": [0.03, 0.04, 0.05],
        }
    )


def test_dashboard_features_match_the_generator():
    assert FEATURES == GENERATOR_FEATURES


def test_load_artifacts_reads_the_committed_demo():
    metrics, baseline, alerts = load_artifacts(ART)
    assert len(metrics) == 12
    assert baseline["accuracy"] == pytest.approx(0.81)
    assert [a["batch"] for a in alerts] == list(range(5, 13))


def test_load_artifacts_missing_dir_raises_file_not_found(tmp_path):
    # app.py turns exactly this into "run run_demo.py first".
    with pytest.raises(FileNotFoundError):
        load_artifacts(str(tmp_path))


def test_load_artifacts_round_trips_a_tmp_dir(tmp_path):
    _metrics().to_csv(tmp_path / "batch_metrics.csv", index=False)
    (tmp_path / "baseline_metrics.json").write_text(
        json.dumps({"accuracy": 0.9, "positive_rate": 0.1})
    )
    (tmp_path / "alerts.json").write_text(
        json.dumps([{"batch": 2, "alerts": ["drift"]}])
    )
    metrics, baseline, alerts = load_artifacts(str(tmp_path))
    assert metrics["batch"].tolist() == [1, 2, 3]
    assert baseline == {"accuracy": 0.9, "positive_rate": 0.1}
    assert alerts == [{"batch": 2, "alerts": ["drift"]}]


def test_build_alert_map_keys_by_batch():
    alerts = [
        {"batch": 5, "alerts": ["a"]},
        {"batch": 6, "alerts": ["b", "c"]},
    ]
    assert build_alert_map(alerts) == {5: ["a"], 6: ["b", "c"]}
    assert build_alert_map([]) == {}


def test_kpi_summary_on_the_committed_demo():
    metrics, baseline, alerts = load_artifacts(ART)
    kpis = kpi_summary(metrics, baseline, build_alert_map(alerts))
    assert kpis == {
        "baseline_accuracy": pytest.approx(0.81),
        "latest_accuracy": pytest.approx(0.6725),
        "alert_batches": 8,
        "total_batches": 12,
        # Batches 10-12 tie on saturated max PSI; the first one wins.
        "worst_max_psi_batch": 10,
    }


def test_kpi_summary_latest_is_the_last_row_not_the_best():
    kpis = kpi_summary(_metrics(), {"accuracy": 0.91}, {2: ["x"]})
    assert kpis["baseline_accuracy"] == pytest.approx(0.91)
    assert kpis["latest_accuracy"] == pytest.approx(0.70)
    assert kpis["alert_batches"] == 1
    assert kpis["total_batches"] == 3
    assert kpis["worst_max_psi_batch"] == 2  # first of the 0.60 tie


def test_psi_table_is_indexed_by_batch_with_feature_columns():
    table = psi_table(_metrics())
    assert list(table.columns) == FEATURES
    assert table.index.tolist() == [1, 2, 3]
    assert table.loc[2, "temp_c"] == pytest.approx(0.60)
    assert table.loc[3, "battery_v"] == pytest.approx(0.60)


def test_psi_table_does_not_mutate_the_metrics_frame():
    metrics = _metrics()
    before = list(metrics.columns)
    psi_table(metrics)
    assert list(metrics.columns) == before


def test_psi_table_accepts_a_feature_subset():
    table = psi_table(_metrics(), features=["battery_v", "temp_c"])
    assert list(table.columns) == ["battery_v", "temp_c"]


def test_psi_cell_color_major_and_small_bands():
    assert psi_cell_color(0.558) == "background-color: #ffb3b3"
    assert psi_cell_color(0.15) == "background-color: #ffe0b3"
    assert psi_cell_color(0.05) == ""


def test_psi_cell_color_boundaries_are_strictly_above():
    # Same > thresholds as the alert policy in src/metrics.py.
    assert psi_cell_color(0.25) == "background-color: #ffe0b3"
    assert psi_cell_color(0.250001) == "background-color: #ffb3b3"
    assert psi_cell_color(0.1) == ""
    assert psi_cell_color(0.100001) == "background-color: #ffe0b3"
