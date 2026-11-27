"""
End-to-end pipeline runner.

    python run_pipeline.py                 # uses config.DATA_MODE (default: demo)
    IAIS_LABEL_SCHEME=normal_vs_anomalous python run_pipeline.py

Runs: load records -> map metadata + leakage-safe split -> build features ->
train classifiers -> train anomaly detectors -> write reports/summary.json.

Nothing here fabricates results: every metric is computed from models actually
trained on the loaded (synthetic or real) audio.
"""
from __future__ import annotations

import json
import time

import config
from datasets.dataset_loader import load_records
from datasets.metadata_mapper import build_metadata, data_backed_classes
from datasets.dataset_validation import validate
from training.feature_builder import build as build_features
from training.train_classifier import train_classifiers
from training.train_anomaly import train_anomaly
from utils.logging_setup import get_logger, set_global_seeds

log = get_logger("pipeline")


def run(force_features: bool = False) -> dict:
    set_global_seeds(config.RANDOM_SEED)
    t0 = time.time()

    log.info("== 1/5 loading records (mode=%s) ==", config.DATA_MODE)
    records = load_records()

    log.info("== 2/5 mapping metadata (scheme=%s) ==", config.LABEL_SCHEME)
    df = build_metadata(records, config.LABEL_SCHEME)
    validation = validate(df)

    log.info("== 3/5 building features ==")
    feats = build_features(df, config.LABEL_SCHEME, use_cache=not force_features)

    log.info("== 4/5 training classifiers ==")
    clf_report = train_classifiers(feats)

    log.info("== 5/5 training anomaly detectors ==")
    anom_report = train_anomaly(feats)

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "config": config.summary(),
        "data_mode": config.DATA_MODE,
        "label_scheme": config.LABEL_SCHEME,
        "data_backed_classes": data_backed_classes(df, config.LABEL_SCHEME),
        "n_recordings": int(len(df)),
        "n_segments": int(len(feats["labels"])),
        "validation": validation,
        "classification_available": clf_report.get("available", False),
        "classification_best": clf_report.get("best_model"),
        "anomaly_available": anom_report.get("available", False),
        "anomaly_best": anom_report.get("best_model"),
        "is_demo": config.DATA_MODE in ("demo", "mixed"),
    }
    (config.REPORTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("pipeline done in %.1fs — summary -> reports/summary.json",
             summary["elapsed_sec"])
    return summary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Run the IAIS training pipeline.")
    ap.add_argument("--force-features", action="store_true",
                    help="rebuild the feature cache from scratch")
    args = ap.parse_args()
    s = run(force_features=args.force_features)
    print(json.dumps(s, indent=2))
