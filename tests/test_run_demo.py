"""Unit tests for run_demo.py -- the one-command demo summary.

format_summary() is pure, so the printed table is pinned exactly.
main() is tested with train/simulate stubbed out and a tmp artifact
dir, so the wiring is covered without retraining or touching the
committed artifacts/.
"""

import json
import os

import pandas as pd
import pytest

import run_demo
from run_demo import format_summary

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "artifacts")

BASELINE = {"accuracy": 0.81, "f1": 0.496, "positive_rate": 0.13}


def _metrics():
    return pd.DataFrame(
        {
            "batch": [1, 2],
            "accuracy": [0.828, 0.762],
            "f1": [0.577, 0.592],
            "max_psi": [0.043, 0.558],
            "max_psi_feature": ["battery_v", "battery_v"],
        }
    )


def test_format_summary_exact_table():
    alerts = [{"batch": 2, "alerts": ["Major drift on 'battery_v'"]}]
    expected = "\n".join(
        [
            "=" * 64,
            "ML MONITORING DASHBOARD - DEMO SUMMARY",
            "=" * 64,
            "Baseline (held-out test): accuracy=0.810, f1=0.496, "
            "positive_rate=0.130",
            "-" * 64,
            "batch accuracy     f1 max_PSI max_PSI_feat  alerts",
            "    1    0.828  0.577   0.043    battery_v  -",
            "    2    0.762  0.592   0.558    battery_v  ALERT",
            "-" * 64,
            "Batches with alerts: [2]",
            "Run the dashboard with: streamlit run dashboard/app.py",
        ]
    )
    assert format_summary(BASELINE, _metrics(), alerts) == expected


def test_format_summary_no_alerts_says_none():
    summary = format_summary(BASELINE, _metrics(), [])
    assert "Batches with alerts: none" in summary
    assert "ALERT" not in summary


def test_format_summary_alert_batches_are_sorted_and_deduped():
    alerts = [
        {"batch": 2, "alerts": ["a"]},
        {"batch": 1, "alerts": ["b"]},
        {"batch": 2, "alerts": ["c"]},
    ]
    summary = format_summary(BASELINE, _metrics(), alerts)
    assert "Batches with alerts: [1, 2]" in summary


def test_format_summary_rounds_to_three_decimals():
    baseline = {"accuracy": 0.12345, "f1": 0.5, "positive_rate": 1.0}
    summary = format_summary(baseline, _metrics(), [])
    assert "accuracy=0.123, f1=0.500, positive_rate=1.000" in summary


def test_format_summary_on_the_committed_demo():
    metrics = pd.read_csv(os.path.join(ART, "batch_metrics.csv"))
    with open(os.path.join(ART, "alerts.json")) as f:
        alerts = json.load(f)
    with open(os.path.join(ART, "baseline_metrics.json")) as f:
        baseline = json.load(f)
    lines = format_summary(baseline, metrics, alerts).splitlines()
    # 6 header lines + 12 batch rows + 3 footer lines.
    assert len(lines) == 21
    assert lines[10].endswith("ALERT")  # batch 5, first drifted batch
    assert lines[-2] == "Batches with alerts: [5, 6, 7, 8, 9, 10, 11, 12]"


def test_main_trains_simulates_then_prints_summary(
    tmp_path, monkeypatch, capsys
):
    _metrics().to_csv(tmp_path / "batch_metrics.csv", index=False)
    (tmp_path / "alerts.json").write_text(
        json.dumps([{"batch": 2, "alerts": ["drift"]}])
    )
    calls = []
    monkeypatch.setattr(run_demo, "ARTIFACT_DIR", str(tmp_path))
    monkeypatch.setattr(
        run_demo, "train_main",
        lambda: calls.append("train") or BASELINE,
    )
    monkeypatch.setattr(
        run_demo, "simulate_main", lambda: calls.append("simulate")
    )

    run_demo.main()

    assert calls == ["train", "simulate"]
    out = capsys.readouterr().out
    assert out.startswith("\n" + "=" * 64)
    assert "Batches with alerts: [2]" in out


def test_main_propagates_a_training_failure(monkeypatch):
    def boom():
        raise RuntimeError("training failed")

    monkeypatch.setattr(run_demo, "train_main", boom)
    monkeypatch.setattr(
        run_demo, "simulate_main",
        lambda: pytest.fail("simulate must not run after a failure"),
    )
    with pytest.raises(RuntimeError, match="training failed"):
        run_demo.main()
