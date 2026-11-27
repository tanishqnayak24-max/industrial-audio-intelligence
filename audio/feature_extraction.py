"""
Shared feature extraction — the single implementation used by BOTH training and
inference. Two representations are produced from the same preprocessed segment:

  * numerical feature vector  -> Random Forest, XGBoost, Autoencoder, IF, OCSVM
  * fixed-size mel spectrogram -> CNN

Because training and inference both import these functions, the feature contract
can never drift between the two.
"""
from __future__ import annotations

import numpy as np

import config
from audio.preprocessing import preprocess_segment


# --------------------------------------------------------------------------- #
# Low-level spectral helpers (librosa)
# --------------------------------------------------------------------------- #
def mel_spectrogram_db(y: np.ndarray) -> np.ndarray:
    """Return a log-mel spectrogram of fixed shape (N_MELS, FIXED_FRAMES)."""
    import librosa

    S = librosa.feature.melspectrogram(
        y=y, sr=config.SAMPLE_RATE, n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH, win_length=config.WIN_LENGTH,
        n_mels=config.N_MELS, fmin=config.FMIN, fmax=config.FMAX, power=2.0,
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    # Fix the time axis to FIXED_FRAMES (pad/truncate).
    frames = S_db.shape[1]
    if frames < config.FIXED_FRAMES:
        S_db = np.pad(S_db, ((0, 0), (0, config.FIXED_FRAMES - frames)),
                      mode="constant", constant_values=S_db.min())
    elif frames > config.FIXED_FRAMES:
        S_db = S_db[:, : config.FIXED_FRAMES]
    # Scale to roughly [0, 1] for the CNN.
    S_db = (S_db - S_db.min()) / (S_db.max() - S_db.min() + 1e-9)
    return S_db.astype(np.float32)


def _mean_std(arr: np.ndarray, axis=-1) -> np.ndarray:
    return np.concatenate([arr.mean(axis=axis), arr.std(axis=axis)])


# --------------------------------------------------------------------------- #
# Public API — operates on a *preprocessed* segment
# --------------------------------------------------------------------------- #
def numerical_features(y: np.ndarray) -> np.ndarray:
    """Fixed-length numerical feature vector (length == config.NUM_FEATURE_DIM)."""
    import librosa

    mfcc = librosa.feature.mfcc(
        y=y, sr=config.SAMPLE_RATE, n_mfcc=config.N_MFCC,
        n_fft=config.N_FFT, hop_length=config.HOP_LENGTH,
    )                                                   # (N_MFCC, T)
    centroid = librosa.feature.spectral_centroid(
        y=y, sr=config.SAMPLE_RATE, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)
    bandwidth = librosa.feature.spectral_bandwidth(
        y=y, sr=config.SAMPLE_RATE, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=config.HOP_LENGTH)
    rms = librosa.feature.rms(y=y, hop_length=config.HOP_LENGTH)

    feats = np.concatenate([
        _mean_std(mfcc, axis=1),            # 2 * N_MFCC
        [centroid.mean(), centroid.std()],
        [bandwidth.mean(), bandwidth.std()],
        [zcr.mean(), zcr.std()],
        [rms.mean(), rms.std()],
    ]).astype(np.float32)
    assert feats.shape[0] == config.NUM_FEATURE_DIM, (
        f"feature dim {feats.shape[0]} != config.NUM_FEATURE_DIM "
        f"{config.NUM_FEATURE_DIM}")
    return feats


def extract_all(y_raw: np.ndarray) -> dict:
    """
    Preprocess a raw segment and return every representation at once.
    Used by both the training feature builder and the inference engine.
    """
    y = preprocess_segment(y_raw)
    return {
        "waveform": y,
        "numerical": numerical_features(y),
        "mel": mel_spectrogram_db(y),       # (N_MELS, FIXED_FRAMES)
    }


# Convenience names used across the codebase
FEATURE_NAMES = (
    [f"mfcc{i}_mean" for i in range(config.N_MFCC)]
    + [f"mfcc{i}_std" for i in range(config.N_MFCC)]
    + ["centroid_mean", "centroid_std", "bandwidth_mean", "bandwidth_std",
       "zcr_mean", "zcr_std", "rms_mean", "rms_std"]
)
