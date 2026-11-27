"""Page 3 — Machine-Condition Classification."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import config
from utils import app_state, theme, plots

st.set_page_config(page_title="Classification", page_icon="🧭", layout="wide")
theme.inject(st)
app_state.init_session(st)
app_state.sidebar_controls(st)

st.title("Machine-Condition Classification")

if not app_state.models_trained():
    st.warning("No trained models yet. Go to **Home** and run the demo pipeline.")
    st.stop()

ss = st.session_state
backed = app_state.data_backed_classes()

# --- Class availability badges (honest about what the data supports) ----- #
st.markdown("### Target classes")
cols = st.columns(len(backed) or 1)
for col, (cls, ok) in zip(cols, backed.items()):
    with col:
        pill = theme.pill("data-backed", "good") if ok else theme.pill("no data", "bad")
        st.markdown(f'<div class="iais-card"><b>{cls}</b><br>{pill}</div>',
                    unsafe_allow_html=True)
if not all(backed.values()):
    st.caption("Classes marked **no data** have no labelled examples under the active "
               "scheme — the classifier cannot predict them, and the UI will not "
               "pretend otherwise.")

st.markdown("---")

# --- Live single-clip classification ------------------------------------ #
st.markdown("### Classify a clip")
up = st.file_uploader("Upload a WAV to classify", type=["wav"], key="clf_up")
if up is not None:
    import librosa
    y, _ = librosa.load(up, sr=config.SAMPLE_RATE, mono=True)
    engine = app_state.get_engine(st, ss.selected_classifier, ss.selected_anomaly)
    r = engine.predict_segment(y[:config.SEGMENT_SAMPLES].astype(np.float32))
    app_state.record_prediction(st, r, source="classify")
    cls = r["classification"]
    c1, c2 = st.columns([1, 1])
    with c1:
        theme.metric_card(st, "Predicted category", cls["predicted"])
        theme.metric_card(st, "Confidence", f'{cls["confidence"]:.0%}')
    with c2:
        st.plotly_chart(plots.prob_bar(cls["probabilities"]), use_container_width=True)

st.markdown("---")

# --- Prediction history (classification view) --------------------------- #
st.markdown("### Prediction history")
if ss.history:
    df = pd.DataFrame(ss.history)[
        ["timestamp", "source", "machine_condition", "confidence",
         "status", "severity"]]
    st.dataframe(df, use_container_width=True, height=300)
else:
    st.caption("No predictions yet — classify a clip above or use Live Monitoring.")
