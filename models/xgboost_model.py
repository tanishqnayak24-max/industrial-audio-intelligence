"""XGBoost classifier on numerical audio features."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

import config


class XGBoostModel:
    name = "XGBoost"
    kind = "classifier"
    feature = "numerical"

    def __init__(self):
        self.scaler = StandardScaler()
        self.le = LabelEncoder()
        self.clf = XGBClassifier(
            n_estimators=config.XGB_N_ESTIMATORS,
            max_depth=config.XGB_MAX_DEPTH,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=config.RANDOM_SEED,
            tree_method="hist",
            eval_metric="mlogloss",
            n_jobs=-1,
        )
        self.classes_: list[str] = []

    def fit(self, X: np.ndarray, y: list[str]):
        Xs = self.scaler.fit_transform(X)
        y_idx = self.le.fit_transform(y)
        self.clf.fit(Xs, y_idx)
        self.classes_ = list(self.le.classes_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = self.clf.predict(self.scaler.transform(X))
        return self.le.inverse_transform(idx)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(self.scaler.transform(X))

    def save(self, path: str | Path):
        joblib.dump({"scaler": self.scaler, "le": self.le, "clf": self.clf,
                     "classes": self.classes_}, path)

    @classmethod
    def load(cls, path: str | Path) -> "XGBoostModel":
        obj = cls()
        d = joblib.load(path)
        obj.scaler, obj.le, obj.clf, obj.classes_ = (
            d["scaler"], d["le"], d["clf"], d["classes"])
        return obj
