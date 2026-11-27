"""Page 1 — Overview Dashboard."""
from __future__ import annotations

import streamlit as st

from utils import app_state, theme

st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")
theme.inject(st)
app_state.init_session(st)
app_state.sidebar_controls(st)

st.title("Overview Dashboard")

summary = app_state.load_summary()
ss = st.session_state

if not app_state.models_trained():
    st.warning("No trained models yet. Go to **Home** and run the demo pipeline.")
    st.stop()

# System / microphone status row
row1 = st.columns(4)
with row1[0]:
    theme.metric_card(st, "System status", "Online", "pipeline ready")
with row1[1]:
    mic = "Monitoring" if ss.monitoring else "Idle"
    theme.metric_card(st, "Microphone", mic, "see Live Monitoring")
with row1[2]:
    theme.metric_card(st, "Selected classifier", ss.selected_classifier or "—")
with row1[3]:
    theme.metric_card(st, "Selected detector", ss.selected_anomaly or "—")

# Current condition / anomaly row (from latest prediction)
latest = ss.history[0] if ss.history else None
row2 = st.columns(4)
with row2[0]:
    theme.metric_card(st, "Current condition",
                      latest["machine_condition"] if latest else "—")
with row2[1]:
    status = latest["anomaly_status"] if latest else "—"
    theme.metric_card(st, "Anomaly status", status)
with row2[2]:
    theme.metric_card(st, "Current anomaly score",
                      f'{latest["anomaly_score"]:.3f}' if latest else "—")
with row2[3]:
    theme.metric_card(st, "Combined verdict", latest["status"] if latest else "—")

# Totals row
row3 = st.columns(3)
with row3[0]:
    theme.metric_card(st, "Total segments analysed", ss.total_segments)
with row3[1]:
    theme.metric_card(st, "Total alerts", ss.total_anomalies)
with row3[2]:
    rate = (ss.total_anomalies / ss.total_segments * 100) if ss.total_segments else 0
    theme.metric_card(st, "Alert rate", f"{rate:.0f}%")

st.markdown("### Configuration")
st.json(summary.get("config", {}))
