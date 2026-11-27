"""Dataset validation checks surfaced on the Dataset Analysis page."""
from __future__ import annotations

import pandas as pd

import config


def validate(df: pd.DataFrame) -> dict:
    """Run integrity checks and return a structured report."""
    report: dict = {"checks": [], "ok": True}

    def check(name: str, passed: bool, detail: str = ""):
        report["checks"].append({"name": name, "passed": bool(passed), "detail": detail})
        if not passed:
            report["ok"] = False

    if df.empty:
        check("non_empty", False, "No recordings loaded.")
        return report

    check("non_empty", True, f"{len(df)} recordings")

    # Every split present?
    splits = set(df["split"].dropna().unique())
    check("all_splits_present", {"train", "val", "test"}.issubset(splits),
          f"splits found: {sorted(splits)}")

    # No machine_id leaks across splits.
    leaks = (df.dropna(subset=["split"])
               .groupby(config.SPLIT_GROUP_KEY)["split"].nunique())
    leaked = leaks[leaks > 1].index.tolist()
    check("no_group_leakage", len(leaked) == 0,
          "clean" if not leaked else f"leaked groups: {leaked[:5]}")

    # Mapped-label coverage.
    unmapped = int(df["mapped_condition"].isna().sum())
    check("labels_mapped", unmapped == 0,
          "all recordings mapped" if unmapped == 0
          else f"{unmapped} recordings have no label under the active scheme "
               f"(expected for MIMII/DCASE under fault_type_5class)")

    # Sampling-rate consistency.
    rates = set(df["sampling_rate"].dropna().unique())
    check("sampling_rate", rates <= {config.SAMPLE_RATE},
          f"rates: {sorted(rates)} (target {config.SAMPLE_RATE})")

    return report


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["mapped_condition", "count"])
    return (df.groupby("mapped_condition").size()
              .reset_index(name="count").sort_values("count", ascending=False))
