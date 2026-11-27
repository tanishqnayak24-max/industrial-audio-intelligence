"""
Live microphone capture.

Two strategies, selected explicitly (Streamlit does NOT support continuous
microphone streaming natively):

  * BrowserMic (streamlit-webrtc) — captures from the *user's browser*; works
    when the app is deployed to a remote host. Recommended.
  * ServerMic (sounddevice)       — captures from the machine *running* Streamlit;
    only meaningful for a local run. Guarded so a missing/failed device never
    crashes the app.

Both feed a thread-safe queue of fixed-length segments. The Streamlit script
drains the queue on each rerun, so audio capture never blocks the UI.
"""
from __future__ import annotations

import queue
import threading
import time

import numpy as np

import config
from utils.logging_setup import get_logger

log = get_logger("live_audio")


class AudioRingBuffer:
    """Accumulates samples and emits fixed-length sliding segments."""

    def __init__(self, seg_samples: int = config.SEGMENT_SAMPLES,
                 hop_samples: int | None = None):
        self.seg = seg_samples
        self.hop = hop_samples or int(config.LIVE_HOP_SECONDS * config.SAMPLE_RATE)
        self._buf = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()

    def push(self, samples: np.ndarray) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        with self._lock:
            self._buf = np.concatenate([self._buf, samples.astype(np.float32)])
            while len(self._buf) >= self.seg:
                out.append(self._buf[: self.seg].copy())
                self._buf = self._buf[self.hop:]
        return out


class ServerMic:
    """Local-only capture via sounddevice on a background thread."""

    def __init__(self, result_queue: "queue.Queue"):
        self.q = result_queue
        self.ring = AudioRingBuffer()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None

    def _run(self):
        try:
            import sounddevice as sd
        except Exception as e:                      # pragma: no cover
            self.error = f"sounddevice unavailable: {e}"
            log.warning(self.error)
            return

        def callback(indata, frames, time_info, status):  # noqa: ANN001
            if status:
                log.debug("sounddevice status: %s", status)
            mono = indata[:, 0] if indata.ndim == 2 else indata
            for seg in self.ring.push(np.asarray(mono, dtype=np.float32)):
                self.q.put((time.time(), seg))

        try:
            with sd.InputStream(samplerate=config.SAMPLE_RATE, channels=1,
                                callback=callback, blocksize=config.HOP_LENGTH):
                while not self._stop.is_set():
                    time.sleep(0.05)
        except Exception as e:                      # pragma: no cover
            self.error = f"microphone error: {e}"
            log.warning(self.error)

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)


def browser_audio_processor_factory(result_queue: "queue.Queue"):
    """
    Returns a streamlit-webrtc AudioProcessor class bound to `result_queue`.
    Imported lazily so the dependency is only needed when live browser capture
    is actually used.
    """
    import av  # noqa: F401  (provided by streamlit-webrtc)

    ring = AudioRingBuffer()

    class _Processor:
        def recv(self, frame):
            samples = frame.to_ndarray()
            mono = samples.mean(axis=0) if samples.ndim == 2 else samples
            mono = mono.astype(np.float32)
            peak = np.max(np.abs(mono)) + 1e-9
            mono = mono / peak
            # Resample if the browser delivered a different rate.
            if frame.sample_rate and frame.sample_rate != config.SAMPLE_RATE:
                import librosa
                mono = librosa.resample(mono, orig_sr=frame.sample_rate,
                                        target_sr=config.SAMPLE_RATE)
            for seg in ring.push(mono):
                result_queue.put((time.time(), seg))
            return frame

    return _Processor
