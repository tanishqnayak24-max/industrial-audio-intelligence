"""Load a trained anomaly detector (+ its threshold) and score features."""
from __future__ import annotations

import json

import config
from models.autoencoder import AutoencoderModel
from models.isolation_forest import IsolationForestModel
from models.one_class_svm import OneClassSVMModel

_REGISTRY = {
    "autoencoder": AutoencoderModel,
    "isolation_forest": IsolationForestModel,
    "one_class_svm": OneClassSVMModel,
}


def _path(key: str):
    return config.SAVED_MODELS_DIR / f"anomaly_{key}"


def available() -> list[str]:
    out = []
    for k in _REGISTRY:
        p = _path(k)
        if p.exists() or (p.parent / (p.name + ".pt")).exists():
            out.append(k)
    return out


def _threshold(key: str) -> float:
    report = config.REPORTS_DIR / "anomaly_report.json"
    if report.exists():
        d = json.loads(report.read_text())
        try:
            return float(d["models"][key]["metrics"]["threshold"])
        except Exception:
            pass
    return 0.0


def load(key: str):
    model = _REGISTRY[key].load(_path(key))
    return model, _threshold(key)


def score_one(model, threshold: float, features: dict) -> dict:
    s = float(model.score(features["numerical"][None])[0])
    return {
        "status": "Anomalous" if s >= threshold else "Normal",
        "anomaly_score": s,
        "threshold": float(threshold),
        "is_anomalous": bool(s >= threshold),
    }
