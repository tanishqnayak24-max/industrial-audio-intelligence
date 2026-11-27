"""
Smoke test — exercises the full pipeline on a tiny synthetic sample so CI (or a
reviewer) can confirm the system is wired correctly in seconds.

Run:  python -m pytest tests/ -q     (or)     python tests/test_smoke.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402


def test_feature_contract():
    """Numerical + mel features have the exact shapes config promises."""
    from audio.feature_extraction import extract_all
    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.1, config.SEGMENT_SAMPLES).astype(np.float32)
    f = extract_all(y)
    assert f["numerical"].shape == (config.NUM_FEATURE_DIM,)
    assert f["mel"].shape == (config.N_MELS, config.FIXED_FRAMES)


def test_train_and_infer(tmp_path=None):
    """Generate a tiny dataset, train one of each model, run combined inference."""
    import pandas as pd
    from datasets.synthetic_demo import synth_recording
    from audio.feature_extraction import extract_all
    from audio.preprocessing import segment
    from models.random_forest import RandomForestModel
    from models.isolation_forest import IsolationForestModel

    # Tiny labelled set: 2 classes x 3 machines x 1 recording.
    X, y, is_norm = [], [], []
    for cls in ["Normal Machine", "Bearing Fault"]:
        for mid in range(3):
            rec = synth_recording(cls, mid, 0)
            for seg in segment(rec):
                X.append(extract_all(seg)["numerical"])
                y.append(cls)
                is_norm.append(cls == "Normal Machine")
    X = np.asarray(X, dtype=np.float32)

    clf = RandomForestModel().fit(X, y)
    assert set(clf.predict(X)).issubset(set(y))

    Xn = X[np.asarray(is_norm)]
    an = IsolationForestModel().fit(Xn)
    scores = an.score(X)
    assert scores.shape[0] == X.shape[0]
    print("smoke: feature_dim ok, RF + IsolationForest trained and scored.")


if __name__ == "__main__":
    test_feature_contract()
    test_train_and_infer()
    print("ALL SMOKE TESTS PASSED")
