"""Streamlit dashboard: model monitoring for the IoT failure predictor.

Reads artifacts/ produced by run_demo.py:
  - batch_metrics.csv, alerts.json, baseline_metrics.json
"""

import os
import sys

import matplotlib.pyplot as plt
import streamlit as st

# The pure data helpers live next to this file (dashboard/data.py);
# make sure that directory is importable however Streamlit was launched.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import (  # noqa: E402
    build_alert_map,
    kpi_summary,
    load_artifacts as _load_artifacts,
    psi_cell_color,
    psi_table,
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(BASE, "artifacts")

st.set_page_config(page_title="ML Monitoring Dashboard", layout="wide")
st.title("📉 ML Monitoring Dashboard — IoT Failure Predictor")


@st.cache_data
def load_artifacts():
    return _load_artifacts(ART)


try:
    metrics, baseline, alerts = load_artifacts()
except FileNotFoundError:
    st.error(
        "Artifacts not found. Run `python run_demo.py` from the project root first."
    )
    st.stop()

alert_map = build_alert_map(alerts)
kpis = kpi_summary(metrics, baseline, alert_map)

# ---- KPI row ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Baseline accuracy", f"{kpis['baseline_accuracy']:.3f}")
c2.metric("Latest batch accuracy", f"{kpis['latest_accuracy']:.3f}")
c3.metric("Batches with alerts", f"{kpis['alert_batches']} / {kpis['total_batches']}")
c4.metric("Worst max-PSI batch", kpis["worst_max_psi_batch"])

# ---- Batch slider ----
batch = st.slider("Production batch", 1, len(metrics), 1)
row = metrics.iloc[batch - 1]

# ---- Accuracy / F1 decay ----
st.subheader("Performance decay over batches")
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(metrics["batch"], metrics["accuracy"], marker="o", label="accuracy")
ax.plot(metrics["batch"], metrics["f1"], marker="s", label="F1")
ax.axhline(baseline["accuracy"], color="gray", linestyle="--", label="baseline accuracy")
ax.set_xlabel("Batch")
ax.set_ylabel("Score")
ax.legend()
ax.grid(alpha=0.3)
st.pyplot(fig)

# ---- PSI heatmap/table ----
st.subheader("PSI per feature per batch (red = major drift, PSI > 0.25)")
st.dataframe(psi_table(metrics).style.map(psi_cell_color).format("{:.3f}"))

# ---- Prediction distribution shift ----
st.subheader(f"Batch {batch}: prediction positive-rate shift")
fig2, ax2 = plt.subplots(figsize=(8, 3.5))
ax2.bar(["baseline", f"batch {batch}"], [baseline["positive_rate"], row["positive_rate_pred"]], color=["gray", "steelblue"])
ax2.set_ylabel("Predicted failure rate")
st.pyplot(fig2)

# ---- Alerts panel ----
st.subheader("🚨 Alerts")
if alert_map:
    for b in sorted(alert_map):
        with st.expander(f"Batch {b} — {len(alert_map[b])} alert(s)", expanded=(b == batch)):
            for a in alert_map[b]:
                st.write("•", a)
else:
    st.success("No alerts raised across all batches.")
