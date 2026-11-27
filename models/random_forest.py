"""Random Forest classifier on numerical audio features."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import config


class RandomForestModel:
    name = "Random Forest"
    kind = "classifier"
    feature = "numerical"

    def __init__(self):
        self.scaler = StandardScaler()
        self.clf = RandomForestClassifier(
            n_estimators=config.RF_N_ESTIMATORS,
            class_weight="balanced",
            random_state=config.RANDOM_SEED,
            n_jobs=-1,
        )
        self.classes_: list[str] = []

    def fit(self, X: np.ndarray, y: list[str]):
        Xs = self.scaler.fit_transform(X)
        self.clf.fit(Xs, y)
        self.classes_ = list(self.clf.classes_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict(self.scaler.transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(self.scaler.transform(X))

    def save(self, path: str | Path):
        joblib.dump({"scaler": self.scaler, "clf": self.clf,
                     "classes": self.classes_}, path)

    @classmethod
    def load(cls, path: str | Path) -> "RandomForestModel":
        obj = cls()
        d = joblib.load(path)
        obj.scaler, obj.clf, obj.classes_ = d["scaler"], d["clf"], d["classes"]
        return obj
