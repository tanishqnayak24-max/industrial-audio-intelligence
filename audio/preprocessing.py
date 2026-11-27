"""
Amplitude normalisation, light noise handling and fixed-duration segmentation.

All parameters come from config.py, so the exact same preprocessing runs during
training and during live/upload inference.
"""
from __future__ import annotations

import numpy as np

import config


def normalize(y: np.ndarray, mode: str = config.NORMALIZE) -> np.ndarray:
    y = y.astype(np.float32)
    if mode == "peak":
        peak = np.max(np.abs(y)) + 1e-9
        return y / peak
    if mode == "rms":
        rms = np.sqrt(np.mean(y ** 2)) + 1e-9
        return y / (rms * 10.0)   # scale so typical rms ~0.1
    return y


def preemphasis(y: np.ndarray, coef: float = 0.97) -> np.ndarray:
    """Mild high-pass pre-emphasis — a cheap, deterministic noise-handling step."""
    if len(y) < 2:
        return y
    return np.append(y[0], y[1:] - coef * y[:-1]).astype(np.float32)


def fix_length(y: np.ndarray, length: int = config.SEGMENT_SAMPLES) -> np.ndarray:
    """Pad with zeros or truncate to exactly `length` samples."""
    if len(y) == length:
        return y
    if len(y) > length:
        return y[:length]
    out = np.zeros(length, dtype=np.float32)
    out[: len(y)] = y
    return out


def segment(y: np.ndarray, seg_samples: int = config.SEGMENT_SAMPLES,
            hop_samples: int | None = None, drop_last_short: bool = True
            ) -> list[np.ndarray]:
    """Split a recording into fixed-length segments (non-overlapping by default)."""
    if hop_samples is None:
        hop_samples = seg_samples
    segments: list[np.ndarray] = []
    for start in range(0, max(1, len(y) - seg_samples + 1), hop_samples):
        seg = y[start:start + seg_samples]
        if len(seg) < seg_samples:
            if drop_last_short:
                continue
            seg = fix_length(seg, seg_samples)
        segments.append(seg)
    if not segments:                       # recording shorter than one segment
        segments.append(fix_length(y, seg_samples))
    return segments


def preprocess_segment(y: np.ndarray) -> np.ndarray:
    """Full deterministic preprocessing for a single segment, ready for features."""
    y = fix_length(y, config.SEGMENT_SAMPLES)
    y = normalize(y, config.NORMALIZE)
    y = preemphasis(y)
    return y
