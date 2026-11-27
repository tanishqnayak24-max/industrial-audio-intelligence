"""Page 7 — Alerts and History."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils import app_state, theme

st.set_page_config(page_title="Alerts & History", page_icon="🔔", layout="wide")
theme.inject(st)
app_state.init_session(st)
app_state.sidebar_controls(st)

st.title("Alerts & History")

ss = st.session_state

cols = st.columns(3)
with cols[0]:
    theme.metric_card(st, "Segments analysed", ss.total_segments)
with cols[1]:
    theme.metric_card(st, "Alerts raised", ss.total_anomalies)
with cols[2]:
    high = sum(1 for h in ss.history if h.get("severity") == "high")
    theme.metric_card(st, "High-severity", high)

if not ss.history:
    st.caption("No predictions yet. Analyse clips in Live Monitoring or "
               "Classification to populate the log.")
    st.stop()

st.markdown("### Filter")
c1, c2 = st.columns(2)
only_alerts = c1.toggle("Only alerts", value=False)
sev = c2.multiselect("Severity", ["high", "medium", "low", "none"],
                     default=["high", "medium", "low", "none"])

rows = [h for h in ss.history
        if (not only_alerts or h["alert"]) and h.get("severity") in sev]

df = pd.DataFrame(rows)[
    ["timestamp", "source", "machine_condition", "anomaly_score", "threshold",
     "severity", "alert", "status", "confidence", "latency_ms"]]


def _style(row):
    color = {"high": theme.COLORS["bad"], "medium": theme.COLORS["warn"],
             "low": theme.COLORS["accent_soft"]}.get(row["severity"], "")
    return [f"color: {color}" if color else "" for _ in row]


st.markdown("### Event log")
st.dataframe(df.style.apply(_style, axis=1), use_container_width=True, height=440)

st.download_button("⬇ Download history (CSV)",
                   df.to_csv(index=False).encode(),
                   file_name="alerts_history.csv", mime="text/csv")

if st.button("Clear history"):
    ss.history = []
    ss.total_segments = 0
    ss.total_anomalies = 0
    ss.anomaly_score_log = []
    st.rerun()
