"""Isolation Forest anomaly detector on numerical features."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

import config


class IsolationForestModel:
    name = "Isolation Forest"
    kind = "anomaly"
    feature = "numerical"

    def __init__(self):
        self.scaler = StandardScaler()
        self.clf = IsolationForest(
            n_estimators=200, contamination="auto",
            random_state=config.RANDOM_SEED, n_jobs=-1)

    def fit(self, X_normal: np.ndarray, X_val_normal=None):
        Xs = self.scaler.fit_transform(X_normal)
        self.clf.fit(Xs)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Higher = more anomalous (negated score_samples)."""
        return -self.clf.score_samples(self.scaler.transform(X))

    def save(self, path: str | Path):
        joblib.dump({"scaler": self.scaler, "clf": self.clf}, path)

    @classmethod
    def load(cls, path: str | Path) -> "IsolationForestModel":
        obj = cls()
        d = joblib.load(path)
        obj.scaler, obj.clf = d["scaler"], d["clf"]
        return obj
