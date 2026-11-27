"""
Shared state, cached loaders and helpers for the Streamlit pages.

Keeps all cross-page wiring in one place: session-state init, cached model /
report loading, and the prediction-history log.
"""
from __future__ import annotations

import json
import queue
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Make the project root importable when Streamlit runs a page in pages/.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402


# --------------------------------------------------------------------------- #
# Cached report / metadata loaders (cheap JSON — reloaded when files change)
# --------------------------------------------------------------------------- #
def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def load_summary():
    return _read_json(config.REPORTS_DIR / "summary.json")


def load_classification_report():
    return _read_json(config.REPORTS_DIR / "classification_report.json")


def load_anomaly_report():
    return _read_json(config.REPORTS_DIR / "anomaly_report.json")


def load_metadata() -> pd.DataFrame:
    if config.METADATA_CSV.exists():
        return pd.read_csv(config.METADATA_CSV)
    return pd.DataFrame()


def data_backed_classes() -> dict:
    s = load_summary()
    return (s or {}).get("data_backed_classes", {})


def models_trained() -> bool:
    s = load_summary()
    return bool(s and (s.get("classification_available") or s.get("anomaly_available")))


# --------------------------------------------------------------------------- #
# Engine (cached as a resource, keyed by selected model names)
# --------------------------------------------------------------------------- #
def get_engine(st, classifier_key: str, anomaly_key: str):
    @st.cache_resource(show_spinner=False)
    def _build(ck, ak, backed_items):
        from inference.prediction_engine import PredictionEngine
        return PredictionEngine(classifier_key=ck, anomaly_key=ak,
                                data_backed=dict(backed_items))
    return _build(classifier_key, anomaly_key, tuple(sorted(data_backed_classes().items())))


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
def init_session(st) -> None:
    ss = st.session_state
    ss.setdefault("history", [])            # list of prediction dicts
    ss.setdefault("total_segments", 0)
    ss.setdefault("total_anomalies", 0)
    ss.setdefault("monitoring", False)
    ss.setdefault("live_queue", queue.Queue())
    ss.setdefault("server_mic", None)
    ss.setdefault("anomaly_score_log", [])  # time series for charts
    clf = _available_classifiers()
    anom = _available_anomaly()
    ss.setdefault("selected_classifier", clf[0] if clf else None)
    ss.setdefault("selected_anomaly", anom[0] if anom else None)


def _available_classifiers():
    try:
        from inference import classifier_inference as ci
        return ci.available()
    except Exception:
        return []


def _available_anomaly():
    try:
        from inference import anomaly_inference as ai
        return ai.available()
    except Exception:
        return []


def record_prediction(st, result: dict, source: str = "upload") -> None:
    """Append one prediction to history + update counters/score log."""
    ss = st.session_state
    cmb = result.get("combined", {})
    anom = result.get("anomaly", {})
    ss.total_segments += 1
    if cmb.get("alert"):
        ss.total_anomalies += 1
    entry = {
        "timestamp": time.strftime("%H:%M:%S"),
        "source": source,
        "machine_condition": cmb.get("machine_condition"),
        "status": cmb.get("status"),
        "anomaly_status": anom.get("status"),
        "anomaly_score": round(float(anom.get("anomaly_score", 0.0)), 4),
        "threshold": round(float(anom.get("threshold", 0.0)), 4),
        "severity": cmb.get("severity"),
        "alert": cmb.get("alert"),
        "confidence": round(float(result.get("classification", {}).get("confidence", 0.0)), 3),
        "latency_ms": round(float(result.get("latency_ms", 0.0)), 1),
    }
    ss.history.insert(0, entry)
    ss.history = ss.history[:500]
    ss.anomaly_score_log.append(
        {"t": len(ss.anomaly_score_log), "score": entry["anomaly_score"],
         "threshold": entry["threshold"]})


def sidebar_controls(st) -> None:
    """Model selectors + data banner shown on every page."""
    from utils import theme
    s = load_summary()
    with st.sidebar:
        st.markdown("### Model selection")
        clf = _available_classifiers()
        anom = _available_anomaly()
        if clf:
            st.session_state.selected_classifier = st.selectbox(
                "Classifier", clf,
                index=clf.index(st.session_state.selected_classifier)
                if st.session_state.selected_classifier in clf else 0)
        if anom:
            st.session_state.selected_anomaly = st.selectbox(
                "Anomaly detector", anom,
                index=anom.index(st.session_state.selected_anomaly)
                if st.session_state.selected_anomaly in anom else 0)
        st.markdown("---")
        if s and s.get("is_demo"):
            st.markdown(theme.pill("SYNTHETIC DEMO DATA", "warn"), unsafe_allow_html=True)
            st.caption("Models are trained for real on synthetic audio. "
                       "Replace with MIMII/DCASE (see README) for real results.")
        elif s:
            st.markdown(theme.pill("REAL DATA", "good"), unsafe_allow_html=True)
        if s:
            st.caption(f"Scheme: `{s.get('label_scheme')}` · "
                       f"{s.get('n_segments','?')} segments")
