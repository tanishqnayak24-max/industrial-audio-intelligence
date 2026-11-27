"""
Dataset loading for the three data modes.

  * demo  -> synthetic recordings (always available)
  * real  -> MIMII / DCASE WAVs on disk (see scan_mimii / scan_dcase)
  * mixed -> both

Real-dataset scanners parse the standard MIMII/DCASE directory conventions and
preserve ONLY the labels that actually exist in those datasets
(normal/anomalous + machine type). They never invent fault-type labels.
"""
from __future__ import annotations

import re
from pathlib import Path

import config
from datasets import synthetic_demo
from utils.logging_setup import get_logger

log = get_logger("dataset_loader")

# Example layout (DCASE 2020 Task 2 / MIMII):
#   <root>/<machine_type>/{train,test}/<normal|anomaly>_id_XX_YYYYYYYY.wav
_FNAME_RE = re.compile(r"(normal|anomaly|anomalous)_id_(\d+)_", re.IGNORECASE)


def scan_real(root: str | Path) -> list[dict]:
    """
    Scan a MIMII/DCASE-style directory. Returns metadata records with ONLY the
    genuine labels (original_condition in {normal, anomalous}, machine_type,
    machine_id). fault_type_5class is left as None — those labels do not exist
    in these datasets.
    """
    root = Path(root)
    records: list[dict] = []
    if not root.exists():
        log.warning("real dataset root not found: %s", root)
        return records

    for wav in root.rglob("*.wav"):
        rel = wav.relative_to(root)
        machine_type = rel.parts[0] if len(rel.parts) > 1 else "unknown"
        m = _FNAME_RE.search(wav.name)
        if m:
            cond = "normal" if m.group(1).lower() == "normal" else "anomalous"
            mid_num = m.group(2)
        else:
            cond = "normal" if "normal" in wav.name.lower() else "unknown"
            mid_num = "00"
        records.append({
            "file_path": str(wav),
            "dataset_source": "mimii_dcase",
            "machine_type": machine_type,
            "machine_id": f"{machine_type}_id{mid_num}",
            "original_condition": cond,
            "fault_type_5class": None,          # NOT available in MIMII/DCASE
            "label_provenance": "dataset_original",
            "sampling_rate": config.SAMPLE_RATE,
            "duration": None,
        })
    log.info("scanned %d real recordings under %s", len(records), root)
    return records


def load_records() -> list[dict]:
    """Return metadata records according to config.DATA_MODE."""
    mode = config.DATA_MODE
    records: list[dict] = []
    if mode in ("demo", "mixed"):
        records += synthetic_demo.generate(force=False)
    if mode in ("real", "mixed"):
        real_root = config.ROOT / "data" / "real"
        records += scan_real(real_root)
        if not records and mode == "real":
            log.warning("DATA_MODE=real but no recordings found. "
                        "Place MIMII/DCASE WAVs under %s (see README).", real_root)
    return records
