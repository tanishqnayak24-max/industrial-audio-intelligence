"""
config.py — Single source of truth for the whole system.

Every module (preprocessing, feature extraction, training AND inference) imports
its parameters from here. Nothing below is duplicated anywhere else in the code,
so training and inference can never silently disagree.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
SAVED_MODELS_DIR = ROOT / "saved_models"
REPORTS_DIR = ROOT / "reports"
CACHE_DIR = ROOT / "data_cache"
DEMO_AUDIO_DIR = CACHE_DIR / "demo_audio"
METADATA_CSV = CACHE_DIR / "dataset_metadata.csv"

for _d in (SAVED_MODELS_DIR, REPORTS_DIR, CACHE_DIR, DEMO_AUDIO_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42

# --------------------------------------------------------------------------- #
# Audio / preprocessing — IDENTICAL for training and inference
# --------------------------------------------------------------------------- #
SAMPLE_RATE = 16_000          # Hz; MIMII/DCASE are 16 kHz
SEGMENT_SECONDS = 2.0         # fixed-duration segment length
SEGMENT_SAMPLES = int(SAMPLE_RATE * SEGMENT_SECONDS)
MONO = True
NORMALIZE = "peak"            # one of {"peak", "rms", "none"}

# Spectral / feature parameters
N_FFT = 1024
HOP_LENGTH = 512
WIN_LENGTH = 1024
N_MELS = 64
N_MFCC = 20
FMIN = 20
FMAX = SAMPLE_RATE // 2

# Fixed mel-spectrogram width (frames) so the CNN always sees the same shape.
FIXED_FRAMES = 1 + SEGMENT_SAMPLES // HOP_LENGTH   # e.g. 63 for 2 s @ hop 512

# Numerical feature-vector length (see audio/feature_extraction.py):
#   mfcc mean+std (2*N_MFCC) + centroid/bandwidth/zcr/rms mean+std (2*4)
NUM_FEATURE_DIM = 2 * N_MFCC + 2 * 4

# --------------------------------------------------------------------------- #
# Label schemes  (see README §"Dataset reality")
# --------------------------------------------------------------------------- #
# The target 5-class schema. These labels DO NOT exist in MIMII/DCASE; they are
# only available when fault-typed audio is supplied (or in synthetic demo mode).
FAULT_TYPE_5CLASS = [
    "Normal Machine",
    "Bearing Fault",
    "Motor Fault",
    "Gear Fault",
    "Background Factory Noise",
]
# The scheme MIMII/DCASE actually support out of the box.
NORMAL_VS_ANOMALOUS = ["Normal", "Anomalous"]

LABEL_SCHEMES = {
    "fault_type_5class": FAULT_TYPE_5CLASS,
    "normal_vs_anomalous": NORMAL_VS_ANOMALOUS,
    "machine_type": None,   # filled dynamically from the data (fan/pump/valve/...)
}

# Active scheme. Overridable via the IAIS_LABEL_SCHEME env var.
LABEL_SCHEME = os.environ.get("IAIS_LABEL_SCHEME", "fault_type_5class")

# Which label is treated as "healthy" for anomaly-detector training.
HEALTHY_LABELS = {"Normal Machine", "Normal"}

# --------------------------------------------------------------------------- #
# Data mode
# --------------------------------------------------------------------------- #
# "demo"  -> synthetic audio only (runs with zero downloads)
# "real"  -> MIMII/DCASE on disk (see datasets/dataset_loader.py)
# "mixed" -> both
DATA_MODE = os.environ.get("IAIS_DATA_MODE", "demo")

# --------------------------------------------------------------------------- #
# Synthetic demo generation
# --------------------------------------------------------------------------- #
DEMO_MACHINE_IDS_PER_CLASS = 6      # distinct "machines" per class -> group split
DEMO_RECORDINGS_PER_MACHINE = 6     # recordings per machine
DEMO_RECORDING_SECONDS = 4.0        # each recording is segmented into 2 s windows

# --------------------------------------------------------------------------- #
# Splits  (grouped by machine identity BEFORE segmentation -> no leakage)
# --------------------------------------------------------------------------- #
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLIT_GROUP_KEY = "machine_id"      # segments from one machine never cross splits

# --------------------------------------------------------------------------- #
# Model training (CPU-friendly defaults)
# --------------------------------------------------------------------------- #
# Classical
RF_N_ESTIMATORS = 300
XGB_N_ESTIMATORS = 300
XGB_MAX_DEPTH = 5

# CNN
CNN_EPOCHS = int(os.environ.get("IAIS_CNN_EPOCHS", 15))
CNN_BATCH_SIZE = 32
CNN_LR = 1e-3
CNN_EARLY_STOP_PATIENCE = 4

# Autoencoder
AE_EPOCHS = int(os.environ.get("IAIS_AE_EPOCHS", 40))
AE_BATCH_SIZE = 32
AE_LR = 1e-3
AE_HIDDEN = [64, 32, 16]            # encoder widths; decoder mirrors it
AE_EARLY_STOP_PATIENCE = 6

# Anomaly threshold: percentile of the anomaly score over *validation normals*.
ANOMALY_THRESHOLD_PERCENTILE = 98.0

TORCH_DEVICE = "cpu"                # keep inference local & CPU-friendly

# --------------------------------------------------------------------------- #
# Real-time monitoring
# --------------------------------------------------------------------------- #
LIVE_WINDOW_SECONDS = SEGMENT_SECONDS
LIVE_HOP_SECONDS = 1.0              # sliding-window hop for continuous inference


def summary() -> dict:
    """Small dict used by the dashboard to show the active configuration."""
    return {
        "sample_rate": SAMPLE_RATE,
        "segment_seconds": SEGMENT_SECONDS,
        "n_mels": N_MELS,
        "n_mfcc": N_MFCC,
        "fixed_frames": FIXED_FRAMES,
        "num_feature_dim": NUM_FEATURE_DIM,
        "label_scheme": LABEL_SCHEME,
        "data_mode": DATA_MODE,
        "device": TORCH_DEVICE,
    }
