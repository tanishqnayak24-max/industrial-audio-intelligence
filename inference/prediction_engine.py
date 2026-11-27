"""
Combined prediction engine.

Runs the selected classifier and the selected anomaly detector on one audio
segment and merges them with EXPLICIT rules:

  * Classification confidence and anomaly score are kept separate and never
    conflated.
  * Background factory noise never raises a machine-fault alert.
  * An anomaly with no confident, data-backed fault explanation is reported as
    an UNEXPLAINED ANOMALY — never assigned an invented fault category.
"""
from __future__ import annotations

import time

import numpy as np

import config
from audio.feature_extraction import extract_all
from audio.preprocessing import segment
from inference import classifier_inference as clf_inf
from inference import anomaly_inference as an_inf

CONF_THRESHOLD = 0.55          # min classifier confidence to "explain" an anomaly
NOISE_LABEL = "Background Factory Noise"


class PredictionEngine:
    def __init__(self, classifier_key: str | None = None,
                 anomaly_key: str | None = None,
                 data_backed: dict | None = None):
        self.classifier_key = classifier_key or (clf_inf.available() or [None])[0]
        self.anomaly_key = anomaly_key or (an_inf.available() or [None])[0]
        self.data_backed = data_backed or {}
        self._clf = clf_inf.load(self.classifier_key) if self.classifier_key else None
        if self.anomaly_key:
            self._anom, self._thr = an_inf.load(self.anomaly_key)
        else:
            self._anom, self._thr = None, 0.0

    # ----------------------------------------------------------------- #
    def predict_segment(self, seg_audio: np.ndarray) -> dict:
        t0 = time.perf_counter()
        feats = extract_all(seg_audio)

        classification = (clf_inf.predict_one(self._clf, feats)
                          if self._clf else None)
        anomaly = (an_inf.score_one(self._anom, self._thr, feats)
                   if self._anom else None)

        combined = self._combine(classification, anomaly)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "classification": classification,
            "anomaly": anomaly,
            "combined": combined,
            "latency_ms": latency_ms,
        }

    def predict_audio(self, audio: np.ndarray) -> list[dict]:
        """Segment a full recording and predict each segment."""
        return [self.predict_segment(s) for s in segment(audio)]

    # ----------------------------------------------------------------- #
    def _combine(self, classification, anomaly) -> dict:
        machine_condition = classification["predicted"] if classification else "Unknown"
        conf = classification["confidence"] if classification else 0.0
        is_anom = anomaly["is_anomalous"] if anomaly else False
        score, thr = (anomaly["anomaly_score"], anomaly["threshold"]) if anomaly else (0, 0)

        # Severity from how far the score exceeds the threshold.
        if not is_anom:
            severity = "none"
        else:
            ratio = score / (thr + 1e-9)
            severity = "high" if ratio >= 1.5 else "medium" if ratio >= 1.15 else "low"

        backed = self.data_backed.get(machine_condition, True)

        # --- Rule set --------------------------------------------------
        if machine_condition == NOISE_LABEL:
            status = "Environmental noise"
            explanation = ("Classified as background factory noise — not a machine "
                           "fault. No fault alert raised even if the anomaly model "
                           "flagged it.")
            alert = False
        elif not is_anom:
            status = "Normal operation"
            explanation = ("Anomaly detector reports normal; classifier best guess "
                           f"is '{machine_condition}'.")
            alert = False
        elif is_anom and classification and machine_condition not in config.HEALTHY_LABELS \
                and conf >= CONF_THRESHOLD and backed:
            status = f"Fault: {machine_condition}"
            explanation = (f"Anomaly detected (score {score:.3f} ≥ {thr:.3f}) and the "
                           f"classifier attributes it to '{machine_condition}' "
                           f"with {conf:.0%} confidence.")
            alert = True
        else:
            # Anomaly present but no confident, data-backed fault class.
            status = "Unexplained anomaly"
            reason = []
            if conf < CONF_THRESHOLD:
                reason.append("classifier confidence low")
            if not backed:
                reason.append(f"'{machine_condition}' not backed by data in the active scheme")
            if machine_condition in config.HEALTHY_LABELS:
                reason.append("classifier says normal")
            explanation = ("Anomaly detected but not matched to a known fault class "
                           f"({'; '.join(reason) or 'ambiguous'}). Flagged for "
                           "inspection rather than assigned an invented fault type.")
            alert = True

        return {"machine_condition": machine_condition, "classifier_confidence": conf,
                "anomaly_status": anomaly["status"] if anomaly else "n/a",
                "severity": severity, "alert": alert, "status": status,
                "explanation": explanation}
