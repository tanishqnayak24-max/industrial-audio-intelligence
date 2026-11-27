"""Train and evaluate the three classifiers (RF, XGBoost, CNN)."""
from __future__ import annotations

import json
import time

import numpy as np

import config
from models.random_forest import RandomForestModel
from models.xgboost_model import XGBoostModel
from models.cnn_model import CNNModel
from training import evaluate_models as ev
from training.feature_builder import labelled_mask
from utils.logging_setup import get_logger

log = get_logger("train_classifier")

_NUMERICAL_MODELS = {"random_forest": RandomForestModel, "xgboost": XGBoostModel}


def _measure_latency(model, X_sample) -> float:
    """Mean per-segment inference latency in milliseconds."""
    n = min(50, len(X_sample))
    if n == 0:
        return 0.0
    t0 = time.perf_counter()
    for i in range(n):
        model.predict(X_sample[i:i + 1])
    return (time.perf_counter() - t0) / n * 1000.0


def train_classifiers(feats: dict) -> dict:
    mask = labelled_mask(feats)
    if mask.sum() == 0:
        log.warning("no labelled segments -> classification skipped "
                    "(expected for real MIMII/DCASE under fault_type_5class)")
        report = {"available": False,
                  "reason": "No segments carry a label under the active scheme. "
                            "Use LABEL_SCHEME=normal_vs_anomalous or machine_type, "
                            "or supply fault-typed recordings."}
        (config.REPORTS_DIR / "classification_report.json").write_text(
            json.dumps(report, indent=2))
        return report

    sub = {k: (v[mask] if isinstance(v, np.ndarray) and v.shape[:1] == mask.shape
               else v) for k, v in feats.items() if k != "key"}
    tr = sub["splits"] == "train"
    va = sub["splits"] == "val"
    te = sub["splits"] == "test"
    labels_sorted = sorted(set(sub["labels"].tolist()))

    results: dict = {"available": True, "models": {}, "labels": labels_sorted}

    for key, Model in _NUMERICAL_MODELS.items():
        log.info("training %s ...", key)
        m = Model().fit(sub["numerical"][tr], list(sub["labels"][tr]))
        y_pred = m.predict(sub["numerical"][te])
        metrics = ev.classification_metrics(sub["labels"][te], y_pred, labels_sorted)
        metrics["inference_latency_ms"] = _measure_latency(m, sub["numerical"][te])
        m.save(config.SAVED_MODELS_DIR / f"{key}.joblib")
        results["models"][key] = {"name": Model.name, "metrics": metrics}
        log.info("%s accuracy=%.3f", key, metrics["accuracy"])

    # CNN on mel spectrograms
    log.info("training cnn ...")
    cnn = CNNModel().fit(sub["mel"][tr], list(sub["labels"][tr]),
                         X_val=sub["mel"][va] if va.sum() else None,
                         y_val=list(sub["labels"][va]) if va.sum() else None)
    y_pred = cnn.predict(sub["mel"][te])
    metrics = ev.classification_metrics(sub["labels"][te], y_pred, labels_sorted)

    # latency for mel-based model
    t0 = time.perf_counter()
    n = min(50, int(te.sum()))
    mel_te = sub["mel"][te]
    for i in range(n):
        cnn.predict(mel_te[i:i + 1])
    metrics["inference_latency_ms"] = (time.perf_counter() - t0) / max(1, n) * 1000.0
    cnn.save(config.SAVED_MODELS_DIR / "cnn.pt")
    results["models"]["cnn"] = {"name": CNNModel.name, "metrics": metrics}
    log.info("cnn accuracy=%.3f", metrics["accuracy"])

    # Best model by test accuracy (selected from ACTUAL results, not assumed).
    best = max(results["models"].items(),
               key=lambda kv: kv[1]["metrics"]["accuracy"])
    results["best_model"] = best[0]
    results["counts"] = {"train": int(tr.sum()), "val": int(va.sum()),
                         "test": int(te.sum())}

    (config.REPORTS_DIR / "classification_report.json").write_text(
        json.dumps(results, indent=2))
    log.info("best classifier: %s", results["best_model"])
    return results
