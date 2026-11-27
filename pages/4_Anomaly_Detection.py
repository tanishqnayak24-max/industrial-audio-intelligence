"""Page 4 — Anomaly Detection."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils import app_state, theme, plots

st.set_page_config(page_title="Anomaly Detection", page_icon="⚠️", layout="wide")
theme.inject(st)
app_state.init_session(st)
app_state.sidebar_controls(st)

st.title("Anomaly Detection")

if not app_state.models_trained():
    st.warning("No trained models yet. Go to **Home** and run the demo pipeline.")
    st.stop()

ss = st.session_state
report = app_state.load_anomaly_report()

if not report or not report.get("available"):
    st.error(report.get("reason", "Anomaly models unavailable.") if report else
             "No anomaly report found.")
    st.stop()

sel = ss.selected_anomaly
model_rep = report["models"].get(sel, {})
m = model_rep.get("metrics", {})

st.markdown(f"### Detector: {model_rep.get('name', sel)}")
cols = st.columns(4)
with cols[0]:
    theme.metric_card(st, "Threshold", f'{m.get("threshold", 0):.3f}',
                      f'{int(100 - 0)}th pct of val-normals')
with cols[1]:
    latest = ss.history[0] if ss.history else None
    theme.metric_card(st, "Latest score",
                      f'{latest["anomaly_score"]:.3f}' if latest else "—")
with cols[2]:
    theme.metric_card(st, "Latest status",
                      latest["anomaly_status"] if latest else "—")
with cols[3]:
    theme.metric_card(st, "ROC-AUC",
                      f'{m.get("roc_auc"):.3f}' if m.get("roc_auc") is not None else "n/a")

# --- Historical anomaly-score graph ------------------------------------- #
st.markdown("### Anomaly score history")
fig = plots.score_timeline(ss.anomaly_score_log)
if fig is not None:
    st.plotly_chart(fig, use_container_width=True)
else:
    st.caption("No live scores yet — analyse clips in Live Monitoring to populate "
               "this graph.")

# --- Detected abnormal events ------------------------------------------- #
st.markdown("### Detected abnormal events")
if ss.history:
    ab = [h for h in ss.history if h["alert"]]
    if ab:
        st.dataframe(pd.DataFrame(ab)[
            ["timestamp", "source", "machine_condition", "anomaly_score",
             "threshold", "severity", "status"]],
            use_container_width=True, height=280)
    else:
        st.caption("No anomalies flagged yet.")
else:
    st.caption("No predictions yet.")
