"""One-Class SVM anomaly detector on numerical features."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler

import config


class OneClassSVMModel:
    name = "One-Class SVM"
    kind = "anomaly"
    feature = "numerical"

    def __init__(self):
        self.scaler = StandardScaler()
        self.clf = OneClassSVM(kernel="rbf", gamma="scale", nu=0.1)

    def fit(self, X_normal: np.ndarray, X_val_normal=None):
        Xs = self.scaler.fit_transform(X_normal)
        self.clf.fit(Xs)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Higher = more anomalous (negated decision_function)."""
        return -self.clf.decision_function(self.scaler.transform(X))

    def save(self, path: str | Path):
        joblib.dump({"scaler": self.scaler, "clf": self.clf}, path)

    @classmethod
    def load(cls, path: str | Path) -> "OneClassSVMModel":
        obj = cls()
        d = joblib.load(path)
        obj.scaler, obj.clf = d["scaler"], d["clf"]
        return obj
