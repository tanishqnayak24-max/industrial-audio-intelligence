"""Page 6 — Dataset Analysis."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils import app_state, theme, plots
from utils.theme import COLORS, PLOTLY_LAYOUT

st.set_page_config(page_title="Dataset Analysis", page_icon="🗂️", layout="wide")
theme.inject(st)
app_state.init_session(st)
app_state.sidebar_controls(st)

st.title("Dataset Analysis")

df = app_state.load_metadata()
summary = app_state.load_summary()

if df.empty:
    st.warning("No dataset metadata yet. Go to **Home** and run the demo pipeline.")
    st.stop()

# --- Headline numbers ---------------------------------------------------- #
cols = st.columns(4)
with cols[0]:
    theme.metric_card(st, "Recordings", len(df))
with cols[1]:
    theme.metric_card(st, "Sources", df["dataset_source"].nunique())
with cols[2]:
    theme.metric_card(st, "Machine IDs", df["machine_id"].nunique())
with cols[3]:
    theme.metric_card(st, "Segments", (summary or {}).get("n_segments", "—"))

# --- Sources + class distribution --------------------------------------- #
c1, c2 = st.columns(2)
with c1:
    st.markdown("### Recordings per source")
    src = df.groupby("dataset_source").size().reset_index(name="count")
    st.dataframe(src, use_container_width=True, hide_index=True)
with c2:
    st.markdown("### Class distribution (mapped)")
    import plotly.graph_objects as go
    dist = (df.groupby("mapped_condition").size()
              .reset_index(name="count").sort_values("count"))
    fig = go.Figure(go.Bar(x=dist["count"], y=dist["mapped_condition"],
                           orientation="h", marker_color=COLORS["accent"]))
    fig.update_layout(**PLOTLY_LAYOUT, height=320, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# --- Splits + sampling rate + duration ---------------------------------- #
c3, c4 = st.columns(2)
with c3:
    st.markdown("### Train / val / test split")
    sp = df.groupby("split").size().reset_index(name="count")
    st.dataframe(sp, use_container_width=True, hide_index=True)
with c4:
    st.markdown("### Sampling rates & duration")
    st.write(f"Sampling rates: {sorted(df['sampling_rate'].dropna().unique().tolist())} Hz")
    if df["duration"].notna().any():
        st.write(f"Duration: {df['duration'].dropna().min():.1f}–"
                 f"{df['duration'].dropna().max():.1f} s")

# --- Missing labels ----------------------------------------------------- #
st.markdown("### Missing / unmapped labels")
missing = int(df["mapped_condition"].isna().sum())
if missing:
    st.markdown(theme.pill(f"{missing} recordings unmapped", "warn"),
                unsafe_allow_html=True)
    st.caption("Expected for real MIMII/DCASE under `fault_type_5class` — those "
               "datasets carry no fault-type labels.")
else:
    st.markdown(theme.pill("All recordings mapped", "good"), unsafe_allow_html=True)

# --- Validation status -------------------------------------------------- #
st.markdown("### Dataset validation")
val = (summary or {}).get("validation", {})
for chk in val.get("checks", []):
    kind = "good" if chk["passed"] else "bad"
    st.markdown(f'{theme.pill("PASS" if chk["passed"] else "FAIL", kind)} '
                f'&nbsp;**{chk["name"]}** — {chk["detail"]}', unsafe_allow_html=True)

with st.expander("Raw metadata (first 100 rows)"):
    st.dataframe(df.head(100), use_container_width=True)
