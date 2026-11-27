"""
Real-Time Audio Intelligence System for Industrial Machine Fault Detection
Streamlit entry point (Home). The seven dashboard pages live in pages/.

    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from utils import app_state, theme

st.set_page_config(page_title="Industrial Audio Intelligence",
                   page_icon="🛠️", layout="wide",
                   initial_sidebar_state="expanded")
theme.inject(st)
app_state.init_session(st)
app_state.sidebar_controls(st)

st.title("Real-Time Audio Intelligence")
st.caption("Industrial Machine Fault Detection · classification + anomaly detection")

summary = app_state.load_summary()

# --- Demo / training banner --------------------------------------------- #
if not app_state.models_trained():
    st.markdown(
        f'<div class="iais-card">{theme.pill("NO TRAINED MODELS", "bad")} '
        "&nbsp; Run the pipeline to generate synthetic demo data and train every "
        "model. This takes ~15s on CPU.</div>", unsafe_allow_html=True)
else:
    cols = st.columns(4)
    with cols[0]:
        theme.metric_card(st, "Data mode", (summary or {}).get("data_mode", "—"))
    with cols[1]:
        theme.metric_card(st, "Label scheme", (summary or {}).get("label_scheme", "—"))
    with cols[2]:
        theme.metric_card(st, "Segments", (summary or {}).get("n_segments", "—"))
    with cols[3]:
        theme.metric_card(st, "Best classifier",
                          (summary or {}).get("classification_best", "—"))

# --- Pipeline controls --------------------------------------------------- #
st.markdown("### Pipeline")
c1, c2 = st.columns([1, 3])
with c1:
    if st.button("▶  Run demo pipeline", type="primary", use_container_width=True):
        with st.spinner("Generating synthetic audio and training all models…"):
            import importlib
            import run_pipeline
            importlib.reload(run_pipeline)
            s = run_pipeline.run()
            st.cache_resource.clear()
            st.cache_data.clear()
        st.success(f"Done in {s['elapsed_sec']}s — "
                   f"best classifier: {s.get('classification_best')}, "
                   f"best anomaly: {s.get('anomaly_best')}")
        st.rerun()
with c2:
    st.caption("Generates clearly-labelled **synthetic** recordings, extracts "
               "features, trains the three classifiers and three anomaly detectors, "
               "evaluates them on a held-out test set (split by machine identity to "
               "prevent leakage), and writes every metric to `reports/`. "
               "No metric is hardcoded.")

# --- How it works -------------------------------------------------------- #
st.markdown("### How this system works")
st.markdown(
    "- **Approach 1 — Classification** (RF, XGBoost, CNN): supervised, predicts the "
    "machine condition under the active label scheme.\n"
    "- **Approach 2 — Anomaly detection** (Autoencoder, Isolation Forest, One-Class "
    "SVM): unsupervised, trained on healthy sound only, flags abnormal sound without "
    "needing examples of every fault.\n"
    "- The two run **independently** and are **evaluated with different metrics**. "
    "They are merged only at interpretation time — background noise never raises a "
    "fault alert, and an anomaly with no confident, data-backed fault class is shown "
    "as an *unexplained anomaly*.")

st.info("Open the pages in the sidebar → Dashboard, Live Monitoring, Classification, "
        "Anomaly Detection, Model Evaluation, Dataset Analysis, Alerts & History.")

with st.expander("⚠️  Dataset reality (read me)"):
    st.markdown(
        "MIMII and DCASE Task 2 are built for **unsupervised, normal-vs-anomalous** "
        "detection. Their only per-clip labels are `normal`/`anomalous` per machine "
        "type. There is **no** `Motor Fault` class, and `Bearing`/`Gearbox` are "
        "machine *types*, not supervised fault labels. So the 5-class fault taxonomy "
        "is only fully available in **demo mode** (synthetic) or when you supply "
        "fault-typed recordings. For real MIMII/DCASE, use "
        "`IAIS_LABEL_SCHEME=normal_vs_anomalous` or `machine_type`.")
