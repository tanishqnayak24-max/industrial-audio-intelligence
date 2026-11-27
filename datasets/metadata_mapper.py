"""
Map raw dataset records to the active LABEL_SCHEME, assign leakage-safe
train/val/test splits (grouped by machine identity), and write the metadata CSV.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from utils.logging_setup import get_logger

log = get_logger("metadata_mapper")


def map_label(record: dict, scheme: str, machine_types: list[str] | None = None):
    """Return the mapped label for one record under `scheme`, or None if the
    record carries no genuine label for that scheme."""
    if scheme == "fault_type_5class":
        return record.get("fault_type_5class")          # None for real MIMII/DCASE
    if scheme == "normal_vs_anomalous":
        cond = record.get("original_condition")
        if cond == "normal":
            return "Normal"
        if cond in ("anomalous", "anomaly"):
            return "Anomalous"
        return None
    if scheme == "machine_type":
        return record.get("machine_type")
    raise ValueError(f"unknown scheme {scheme}")


def _assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign each *machine_id* (group) to train/val/test, independently within each
    mapped-label so every class appears in every split. Segments inherit their
    recording's split, so no machine is split across sets -> no leakage.
    """
    rng = np.random.default_rng(config.RANDOM_SEED)
    df = df.copy()
    df["split"] = None
    r = config.SPLIT_RATIOS
    for label, grp in df.groupby("mapped_condition", dropna=True):
        groups = grp[config.SPLIT_GROUP_KEY].unique()
        rng.shuffle(groups)
        n = len(groups)
        n_tr = max(1, int(round(n * r["train"])))
        n_va = max(1, int(round(n * r["val"]))) if n - n_tr > 1 else 0
        tr, va, te = (set(groups[:n_tr]),
                      set(groups[n_tr:n_tr + n_va]),
                      set(groups[n_tr + n_va:]))
        if not te:                       # ensure a non-empty test set
            te = {groups[-1]}
            tr.discard(groups[-1]); va.discard(groups[-1])
        for g in groups:
            split = "train" if g in tr else "val" if g in va else "test"
            mask = (df[config.SPLIT_GROUP_KEY] == g) & (df["mapped_condition"] == label)
            df.loc[mask, "split"] = split
    return df


def build_metadata(records: list[dict], scheme: str | None = None) -> pd.DataFrame:
    """Build the full metadata DataFrame (one row per recording) and persist CSV."""
    scheme = scheme or config.LABEL_SCHEME
    df = pd.DataFrame(records)
    if df.empty:
        log.warning("no records to map")
        df.to_csv(config.METADATA_CSV, index=False)
        return df

    machine_types = sorted(df["machine_type"].dropna().unique().tolist())
    df["mapped_condition"] = df.apply(
        lambda row: map_label(row.to_dict(), scheme, machine_types), axis=1)
    df["label_scheme"] = scheme

    df = _assign_splits(df)
    df.to_csv(config.METADATA_CSV, index=False)
    log.info("metadata written: %s (%d recordings, scheme=%s)",
             config.METADATA_CSV, len(df), scheme)
    return df


def data_backed_classes(df: pd.DataFrame, scheme: str | None = None) -> dict:
    """Return {class_name: bool} — whether each target class has real data."""
    scheme = scheme or config.LABEL_SCHEME
    present = set(df["mapped_condition"].dropna().unique()) if not df.empty else set()
    if scheme == "fault_type_5class":
        target = config.FAULT_TYPE_5CLASS
    elif scheme == "normal_vs_anomalous":
        target = config.NORMAL_VS_ANOMALOUS
    else:
        target = sorted(present)
    return {c: (c in present) for c in target}
