"""Metric helpers — kept separate so classification and anomaly metrics never mix."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score,
                             average_precision_score, roc_curve,
                             precision_recall_curve)


def classification_metrics(y_true, y_pred, labels) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro",
                                                 zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro",
                                            zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro",
                                   zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": list(labels),
        "report": classification_report(y_true, y_pred, labels=labels,
                                        zero_division=0, output_dict=True),
    }


def anomaly_metrics(y_true_binary, scores, threshold) -> dict:
    """y_true_binary: 1=anomalous, 0=normal. scores: higher=more anomalous."""
    y_true = np.asarray(y_true_binary)
    scores = np.asarray(scores)
    y_pred = (scores >= threshold).astype(int)

    out = {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    # FPR
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    out["false_positive_rate"] = float(fp / (fp + tn)) if (fp + tn) else 0.0

    # Threshold-free metrics need both classes present.
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, scores))
        out["pr_auc"] = float(average_precision_score(y_true, scores))
        fpr, tpr, _ = roc_curve(y_true, scores)
        prec, rec, _ = precision_recall_curve(y_true, scores)
        out["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        out["pr_curve"] = {"precision": prec.tolist(), "recall": rec.tolist()}
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return out
