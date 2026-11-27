"""
Synthetic demo data generator.

Generates clearly-labelled SYNTHETIC industrial-machine audio so the whole
pipeline (feature extraction -> real model training -> evaluation -> inference
-> dashboard) runs end to end with zero downloads.

IMPORTANT: this is synthetic audio. Every record it produces is tagged
label_provenance="synthetic_demo" and the dashboard banners it as demo data.
It NEVER hardcodes predictions or metrics — models are trained for real on
these signals. The five acoustic signatures below are deliberately separable so
the demo is informative, but they are physically motivated, not fabricated
results.
"""
from __future__ import annotations

import numpy as np
import soundfile as sf

import config
from utils.logging_setup import get_logger

log = get_logger("synthetic_demo")

SR = config.SAMPLE_RATE
DUR = config.DEMO_RECORDING_SECONDS
N = int(SR * DUR)
_t = np.arange(N) / SR


def _harmonic(f0: float, n_harm: int, decay: float, rng) -> np.ndarray:
    y = np.zeros(N, dtype=np.float32)
    for h in range(1, n_harm + 1):
        amp = decay ** (h - 1) * (0.9 + 0.2 * rng.random())
        y += amp * np.sin(2 * np.pi * f0 * h * _t + rng.random() * 2 * np.pi)
    return y


def _impulse_train(rate_hz: float, ring_hz: float, rng) -> np.ndarray:
    """Bearing-defect-like decaying resonances at `rate_hz` repetitions/sec."""
    y = np.zeros(N, dtype=np.float32)
    period = int(SR / rate_hz)
    ring = np.exp(-np.linspace(0, 1, int(SR * 0.02)) * 40.0)
    ring = ring * np.sin(2 * np.pi * ring_hz * np.arange(len(ring)) / SR)
    for start in range(0, N - len(ring), period):
        jitter = int(rng.normal(0, period * 0.03))
        s = max(0, start + jitter)
        y[s:s + len(ring)] += ring.astype(np.float32)
    return y


def _machine_params(cls: str, machine_id: int) -> dict:
    """Per-machine base parameters so machines of a class differ (group split)."""
    rng = np.random.default_rng(hash((cls, machine_id)) % (2**32))
    base_f0 = 50 + rng.integers(0, 5)           # mains-ish fundamental (low spread)
    return {"f0": float(base_f0), "level": 0.7 + 0.15 * rng.random(),
            "gear_mesh": 400 + rng.integers(0, 250),
            "bearing_rate": 110 + rng.integers(0, 70)}


def _add_realism(y: np.ndarray, rng) -> np.ndarray:
    """Mix in shared factory background at a random SNR + random gain, so the
    synthetic classes overlap like real recordings instead of being trivially
    separable."""
    sig_power = np.mean(y ** 2) + 1e-9
    snr_db = rng.uniform(6.0, 16.0)                 # realistic, variable SNR
    noise_power = sig_power / (10 ** (snr_db / 10))
    # Shared low-frequency factory rumble common to every class.
    white = rng.normal(0, 1, N).astype(np.float32)
    rumble = np.cumsum(white)
    rumble = rumble / (np.std(rumble) + 1e-9)
    bg = 0.6 * rumble + 0.4 * white
    bg = bg / (np.std(bg) + 1e-9) * np.sqrt(noise_power)
    gain = rng.uniform(0.85, 1.0)
    return (gain * y + bg).astype(np.float32)


def synth_recording(cls: str, machine_id: int, rec_idx: int) -> np.ndarray:
    p = _machine_params(cls, machine_id)
    rng = np.random.default_rng(hash((cls, machine_id, rec_idx)) % (2**32))
    noise = rng.normal(0, 0.03, N).astype(np.float32)
    f0 = p["f0"]

    if cls == "Normal Machine":
        y = p["level"] * _harmonic(f0, 6, 0.6, rng) + noise

    elif cls == "Bearing Fault":
        y = (0.8 * p["level"] * _harmonic(f0, 5, 0.6, rng)
             + 0.6 * _impulse_train(p["bearing_rate"], ring_hz=3800, rng=rng)
             + noise)

    elif cls == "Motor Fault":
        # amplitude-modulated hum + harmonic distortion + electrical buzz
        am = 1.0 + 0.5 * np.sin(2 * np.pi * 7.0 * _t)
        y = (p["level"] * am * _harmonic(f0, 8, 0.75, rng)
             + 0.25 * np.sign(_harmonic(f0 * 2, 3, 0.8, rng))   # clipping-like
             + 0.15 * rng.normal(0, 1, N).astype(np.float32)
             + noise)

    elif cls == "Gear Fault":
        mesh = p["gear_mesh"]
        rot = f0 / 2
        sidebands = (np.sin(2 * np.pi * mesh * _t)
                     * (1.0 + 0.8 * np.sin(2 * np.pi * rot * _t)))
        y = (0.7 * p["level"] * _harmonic(f0, 4, 0.6, rng)
             + 0.6 * sidebands.astype(np.float32) + noise)

    elif cls == "Background Factory Noise":
        # broadband coloured noise, no tonal machine component
        white = rng.normal(0, 1, N).astype(np.float32)
        b = np.cumsum(white)                       # brown-ish (low-freq heavy)
        b = b / (np.max(np.abs(b)) + 1e-9)
        y = 0.6 * b + 0.3 * white * 0.2
    else:
        raise ValueError(f"unknown class {cls}")

    y = y.astype(np.float32)
    if cls != "Background Factory Noise":
        y = _add_realism(y, rng)
    y = y / (np.max(np.abs(y)) + 1e-9) * 0.9
    return y


def generate(force: bool = False) -> list[dict]:
    """
    Generate the full synthetic set on disk and return metadata records.
    Returns a list of dicts (one per *recording*, before segmentation).
    """
    records: list[dict] = []
    config.DEMO_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    for cls in config.FAULT_TYPE_5CLASS:
        safe_cls = cls.replace(" ", "_")
        for mid in range(config.DEMO_MACHINE_IDS_PER_CLASS):
            machine_id = f"{safe_cls}_m{mid:02d}"
            for r in range(config.DEMO_RECORDINGS_PER_MACHINE):
                fname = f"{machine_id}_r{r:02d}.wav"
                fpath = config.DEMO_AUDIO_DIR / fname
                if force or not fpath.exists():
                    y = synth_recording(cls, mid, r)
                    sf.write(str(fpath), y, SR, subtype="PCM_16")
                records.append({
                    "file_path": str(fpath),
                    "dataset_source": "synthetic_demo",
                    "machine_type": "synthetic",
                    "machine_id": machine_id,
                    "original_condition": "normal" if cls == "Normal Machine" else "anomalous",
                    "fault_type_5class": cls,
                    "label_provenance": "synthetic_demo",
                    "sampling_rate": SR,
                    "duration": DUR,
                })
    log.info("synthetic demo: %d recordings across %d classes",
             len(records), len(config.FAULT_TYPE_5CLASS))
    return records
