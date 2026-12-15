"""Contract tests for the committed artifacts/ the dashboard reads.

The train/simulate tests run against tmp dirs, so nothing pinned the
shape of the artifacts actually committed to the repo. If a future
demo run changes a column name or the alert format, the Streamlit
dashboard would break silently -- these tests catch that instead.
They only read artifacts/, never write to it.
"""

import json
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "artifacts")

sys.path.insert(0, os.path.join(ROOT, "src"))

from src.make_data import FEATURES  # noqa: E402
from src.metrics import ACCURACY_DROP_ALERT, PSI_ALERT  # noqa: E402
from src.simulate import N_BATCHES, batch_plan  # noqa: E402


@pytest.fixture(scope="module")
def baseline():
    with open(os.path.join(ART, "baseline_metrics.json")) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def metrics():
    return pd.read_csv(os.path.join(ART, "batch_metrics.csv"))


@pytest.fixture(scope="module")
def alerts():
    with open(os.path.join(ART, "alerts.json")) as f:
        return json.load(f)


def test_baseline_metrics_shape_and_values(baseline):
    assert set(baseline) == {"accuracy", "f1", "positive_rate", "n_train"}
    # Seeded training run (see tests/test_train.py).
    assert baseline["accuracy"] == pytest.approx(0.81)
    assert baseline["f1"] == pytest.approx(0.4956, abs=1e-3)
    assert baseline["positive_rate"] == pytest.approx(0.13)
    assert baseline["n_train"] == 2400


def test_batch_metrics_has_one_row_per_batch(metrics):
    assert len(metrics) == N_BATCHES
    assert metrics["batch"].tolist() == list(range(1, N_BATCHES + 1))


def test_batch_metrics_columns_cover_every_feature(metrics):
    expected = {
        "batch", "drift_shift", "concept_flip", "accuracy", "f1",
        "positive_rate", "max_psi", "max_psi_feature",
        "positive_rate_pred",
    }
    expected |= {f"psi_{f}" for f in FEATURES}
    expected |= {f"ks_{f}" for f in FEATURES}
    assert expected <= set(metrics.columns)


def test_batch_metrics_drift_columns_match_batch_plan(metrics):
    for _, row in metrics.iterrows():
        drift_shift, concept_flip = batch_plan(int(row["batch"]))
        assert row["drift_shift"] == drift_shift
        assert row["concept_flip"] == concept_flip


def test_batch_metrics_scores_and_ks_are_bounded(metrics):
    for col in ("accuracy", "f1", "positive_rate", "positive_rate_pred"):
        assert metrics[col].between(0, 1).all(), col
    for f in FEATURES:
        assert metrics[f"ks_{f}"].between(0, 1).all(), f
        assert (metrics[f"psi_{f}"] >= 0).all(), f


def test_max_psi_matches_per_feature_columns(metrics):
    psi_cols = [f"psi_{f}" for f in FEATURES]
    assert metrics["max_psi"].tolist() == pytest.approx(
        metrics[psi_cols].max(axis=1).tolist()
    )
    for _, row in metrics.iterrows():
        assert row["max_psi_feature"] in FEATURES
        assert row[f"psi_{row['max_psi_feature']}"] == pytest.approx(
            row["max_psi"]
        )


def test_clean_batches_stay_below_the_psi_alert(metrics):
    clean = metrics[metrics["batch"] <= 4]
    assert (clean["max_psi"] < PSI_ALERT).all()


def test_alerts_start_on_the_first_drifted_batch(alerts):
    # The README's headline result: drift is caught in batch 5, the
    # first drifted batch, before the accuracy alert would fire.
    assert [a["batch"] for a in alerts] == list(range(5, N_BATCHES + 1))
    assert alerts[0]["alerts"] == [
        "Major drift on 'battery_v': PSI=0.558"
    ]


def test_every_alert_batch_really_breaches_a_threshold(
    metrics, baseline, alerts
):
    by_batch = metrics.set_index("batch")
    for entry in alerts:
        row = by_batch.loc[entry["batch"]]
        psi_breach = any(row[f"psi_{f}"] > PSI_ALERT for f in FEATURES)
        accuracy_breach = (
            baseline["accuracy"] - row["accuracy"] > ACCURACY_DROP_ALERT
        )
        assert psi_breach or accuracy_breach
        assert entry["alerts"]  # no empty alert lists


def test_no_alert_is_missing_for_a_breaching_batch(
    metrics, baseline, alerts
):
    alerted = {a["batch"] for a in alerts}
    for _, row in metrics.iterrows():
        breaches = (
            any(row[f"psi_{f}"] > PSI_ALERT for f in FEATURES)
            or baseline["accuracy"] - row["accuracy"]
            > ACCURACY_DROP_ALERT
        )
        assert breaches == (int(row["batch"]) in alerted)
