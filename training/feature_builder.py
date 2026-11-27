"""
Turn the metadata DataFrame into per-segment feature arrays, using the SAME
feature extraction as inference. Segments inherit their recording's split and
label, so the leakage-safe grouping done in metadata_mapper is preserved.

Assembled features are cached to disk so repeated training runs are fast.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

import config
from audio.audio_loader import load_wav
from audio.feature_extraction import extract_all
from audio.preprocessing import segment
from utils.logging_setup import get_logger

log = get_logger("feature_builder")

_CACHE = config.CACHE_DIR / "features.npz"


def _cache_key(df: pd.DataFrame, scheme: str) -> str:
    h = hashlib.sha256()
    h.update(scheme.encode())
    h.update(str(len(df)).encode())
    h.update(",".join(sorted(df["file_path"].astype(str))).encode())
    h.update(str(config.summary()).encode())
    return h.hexdigest()[:16]


def build(df: pd.DataFrame, scheme: str | None = None, use_cache: bool = True) -> dict:
    scheme = scheme or config.LABEL_SCHEME
    key = _cache_key(df, scheme)

    if use_cache and _CACHE.exists():
        cached = np.load(_CACHE, allow_pickle=True)
        if str(cached.get("key")) == key:
            log.info("features: cache hit (%s segments)", len(cached["labels"]))
            return {k: cached[k] for k in cached.files}

    num, mel, labels, splits, is_normal, mids = [], [], [], [], [], []
    for _, row in df.iterrows():
        try:
            y = load_wav(row["file_path"])
        except Exception as e:  # pragma: no cover
            log.warning("skip %s (%s)", row["file_path"], e)
            continue
        for seg in segment(y):
            f = extract_all(seg)
            num.append(f["numerical"])
            mel.append(f["mel"])
            labels.append(row.get("mapped_condition"))
            splits.append(row.get("split"))
            is_normal.append(1 if row.get("original_condition") == "normal" else 0)
            mids.append(row.get("machine_id"))

    out = {
        "numerical": np.asarray(num, dtype=np.float32),
        "mel": np.asarray(mel, dtype=np.float32),
        "labels": np.asarray(labels, dtype=object),
        "splits": np.asarray(splits, dtype=object),
        "is_normal": np.asarray(is_normal, dtype=np.int64),
        "machine_id": np.asarray(mids, dtype=object),
        "key": key,
    }
    np.savez(_CACHE, **out)
    log.info("features built: %d segments (scheme=%s)", len(out["labels"]), scheme)
    return out


def split_mask(feats: dict, split: str) -> np.ndarray:
    return feats["splits"] == split


def labelled_mask(feats: dict) -> np.ndarray:
    """Segments that have a non-null mapped label (for supervised training)."""
    return np.array([l is not None and l == l for l in feats["labels"]])  # noqa: E741
