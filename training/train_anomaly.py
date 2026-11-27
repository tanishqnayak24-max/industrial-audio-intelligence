"""Train and evaluate the three anomaly detectors (AE, IsolationForest, OCSVM).

All are fit on NORMAL segments only. The decision threshold is set from the
anomaly-score distribution over VALIDATION NORMALS, then evaluated on the test
set (which contains both normal and anomalous segments).
"""
from __future__ import annotations

import json
import time

import numpy as np

import config
from models.autoencoder import AutoencoderModel
from models.isolation_forest import IsolationForestModel
from models.one_class_svm import OneClassSVMModel
from training import evaluate_models as ev
from utils.logging_setup import get_logger

log = get_logger("train_anomaly")

_MODELS = {
    "autoencoder": AutoencoderModel,
    "isolation_forest": IsolationForestModel,
    "one_class_svm": OneClassSVMModel,
}


def _latency(model, X_sample) -> float:
    n = min(50, len(X_sample))
    if n == 0:
        return 0.0
    t0 = time.perf_counter()
    for i in range(n):
        model.score(X_sample[i:i + 1])
    return (time.perf_counter() - t0) / n * 1000.0


def train_anomaly(feats: dict) -> dict:
    X = feats["numerical"]
    splits = feats["splits"]
    is_normal = feats["is_normal"]

    tr_norm = (splits == "train") & (is_normal == 1)
    va_norm = (splits == "val") & (is_normal == 1)
    te = splits == "test"

    if tr_norm.sum() == 0 or te.sum() == 0:
        report = {"available": False,
                  "reason": "Not enough normal/test segments to train anomaly models."}
        (config.REPORTS_DIR / "anomaly_report.json").write_text(json.dumps(report, indent=2))
        return report

    y_true_te = 1 - is_normal[te]       # 1 = anomalous, 0 = normal
    results: dict = {"available": True, "models": {}}

    for key, Model in _MODELS.items():
        log.info("training %s (on %d normal segments) ...", key, int(tr_norm.sum()))
        m = Model().fit(X[tr_norm], X[va_norm] if va_norm.sum() else None)

        # Threshold from validation normals (fallback to train normals).
        ref = X[va_norm] if va_norm.sum() else X[tr_norm]
        thr = float(np.percentile(m.score(ref), config.ANOMALY_THRESHOLD_PERCENTILE))

        scores_te = m.score(X[te])
        metrics = ev.anomaly_metrics(y_true_te, scores_te, thr)
        metrics["inference_latency_ms"] = _latency(m, X[te])

        m.save(config.SAVED_MODELS_DIR / f"anomaly_{key}")
        results["models"][key] = {"name": Model.name, "metrics": metrics}
        auc = metrics.get("roc_auc")
        log.info("%s roc_auc=%s", key, f"{auc:.3f}" if auc is not None else "n/a")

    # Best anomaly model by ROC-AUC (from actual results).
    scored = {k: v["metrics"].get("roc_auc") or 0.0 for k, v in results["models"].items()}
    results["best_model"] = max(scored, key=scored.get)
    results["counts"] = {"train_normal": int(tr_norm.sum()),
                         "val_normal": int(va_norm.sum()), "test": int(te.sum())}

    (config.REPORTS_DIR / "anomaly_report.json").write_text(json.dumps(results, indent=2))
    log.info("best anomaly model: %s", results["best_model"])
    return results
