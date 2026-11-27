"""Page 5 — Model Evaluation and Comparison.

Classification and anomaly detection are shown in SEPARATE panels with
task-appropriate metrics. They are never compared as if the same task.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils import app_state, theme, plots

st.set_page_config(page_title="Model Evaluation", page_icon="📐", layout="wide")
theme.inject(st)
app_state.init_session(st)
app_state.sidebar_controls(st)

st.title("Model Evaluation & Comparison")

clf_rep = app_state.load_classification_report()
an_rep = app_state.load_anomaly_report()

if not clf_rep and not an_rep:
    st.warning("No trained models yet. Go to **Home** and run the demo pipeline.")
    st.stop()

# =====================================================================  CLF
st.markdown("## Approach 1 — Classification")
st.caption("Metrics: accuracy, precision, recall, F1, confusion matrix, latency.")
if clf_rep and clf_rep.get("available"):
    rows = []
    for key, v in clf_rep["models"].items():
        mm = v["metrics"]
        rows.append({"model": v["name"], "accuracy": mm["accuracy"],
                     "precision": mm["precision_macro"], "recall": mm["recall_macro"],
                     "f1": mm["f1_macro"], "latency_ms": mm["inference_latency_ms"]})
    df = pd.DataFrame(rows).set_index("model")
    st.dataframe(df.style.format("{:.3f}", subset=["accuracy", "precision",
                                                   "recall", "f1"])
                 .format("{:.2f}", subset=["latency_ms"]),
                 use_container_width=True)
    st.caption(f"Best (by test accuracy): **{clf_rep.get('best_model')}** — "
               "selected from actual validation/test results, not assumed.")

    acc = {v["name"]: v["metrics"]["accuracy"] for v in clf_rep["models"].values()}
    c1, c2 = st.columns([1, 1])
    with c1:
        st.plotly_chart(plots.metric_bars(acc, "accuracy", "Classifier accuracy"),
                        use_container_width=True)
    with c2:
        pick = st.selectbox("Confusion matrix for",
                            list(clf_rep["models"].keys()))
        mm = clf_rep["models"][pick]["metrics"]
        st.plotly_chart(plots.confusion_fig(mm["confusion_matrix"], mm["labels"]),
                        use_container_width=True)
else:
    reason = (clf_rep or {}).get("reason", "Classification not available.")
    st.info(reason)

st.markdown("---")

# =================================================================  ANOMALY
st.markdown("## Approach 2 — Anomaly detection")
st.caption("Metrics: ROC-AUC, PR-AUC, precision, recall, false-positive rate, "
           "ROC/PR curves, latency. (Different task — not comparable to the above.)")
if an_rep and an_rep.get("available"):
    rows, roc_curves, pr_curves = [], {}, {}
    for key, v in an_rep["models"].items():
        mm = v["metrics"]
        rows.append({"model": v["name"],
                     "roc_auc": mm.get("roc_auc"), "pr_auc": mm.get("pr_auc"),
                     "precision": mm["precision"], "recall": mm["recall"],
                     "fpr": mm["false_positive_rate"],
                     "latency_ms": mm["inference_latency_ms"]})
        roc_curves[v["name"]] = mm.get("roc_curve")
        pr_curves[v["name"]] = mm.get("pr_curve")
    df = pd.DataFrame(rows).set_index("model")
    st.dataframe(df, use_container_width=True)
    st.caption(f"Best (by ROC-AUC): **{an_rep.get('best_model')}**")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plots.roc_fig(roc_curves), use_container_width=True)
    with c2:
        st.plotly_chart(plots.pr_fig(pr_curves), use_container_width=True)
else:
    reason = (an_rep or {}).get("reason", "Anomaly detection not available.")
    st.info(reason)
