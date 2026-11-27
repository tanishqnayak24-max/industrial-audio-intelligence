"""WAV loading + mono/resample standardisation."""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

import config
from utils.logging_setup import get_logger

log = get_logger("audio_loader")


def load_wav(path: str | Path, sr: int = config.SAMPLE_RATE,
             mono: bool = config.MONO) -> np.ndarray:
    """Load an audio file as float32 mono at the configured sample rate."""
    y, _ = librosa.load(str(path), sr=sr, mono=mono)
    return y.astype(np.float32)


def ensure_mono(y: np.ndarray) -> np.ndarray:
    if y.ndim == 2:
        y = librosa.to_mono(y)
    return y.astype(np.float32)


def resample(y: np.ndarray, orig_sr: int, target_sr: int = config.SAMPLE_RATE) -> np.ndarray:
    if orig_sr == target_sr:
        return y.astype(np.float32)
    return librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)
