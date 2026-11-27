"""Load a trained classifier and run inference on extracted features."""
from __future__ import annotations

import numpy as np

import config
from models.random_forest import RandomForestModel
from models.xgboost_model import XGBoostModel
from models.cnn_model import CNNModel

_REGISTRY = {
    "random_forest": (RandomForestModel, config.SAVED_MODELS_DIR / "random_forest.joblib"),
    "xgboost": (XGBoostModel, config.SAVED_MODELS_DIR / "xgboost.joblib"),
    "cnn": (CNNModel, config.SAVED_MODELS_DIR / "cnn.pt"),
}


def available() -> list[str]:
    return [k for k, (_, p) in _REGISTRY.items() if p.exists()]


def load(key: str):
    Model, path = _REGISTRY[key]
    return Model.load(path)


def predict_one(model, features: dict) -> dict:
    """Return predicted label, confidence and full probability vector."""
    X = features["mel"][None] if model.feature == "mel" else features["numerical"][None]
    proba = model.predict_proba(X)[0]
    idx = int(np.argmax(proba))
    return {
        "predicted": model.classes_[idx],
        "confidence": float(proba[idx]),
        "probabilities": {c: float(p) for c, p in zip(model.classes_, proba)},
    }
