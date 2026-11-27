"""Voice activity detection: is someone actually talking right now?

Phase 1 decided "you're talking" by loudness, so keyboards, fans, and game audio could fool it.
Silero VAD is a tiny neural net trained to recognize human speech. It runs on the CPU in well
under a millisecond per 32 ms slice of audio, so it can listen all day for free.
"""

from __future__ import annotations

import numpy as np

FRAME = 512          # Silero needs exactly 512 samples per call at 16 kHz (32 ms)
SAMPLE_RATE = 16000


class SileroVAD:
    def __init__(self) -> None:
        import torch
        from silero_vad import load_silero_vad

        threads = torch.get_num_threads()
        self._model = load_silero_vad(onnx=True)
        torch.set_num_threads(threads)  # silero sets torch to 1 thread on import; put it back
        self._torch = torch

    def __call__(self, frame: np.ndarray) -> float:
        """Speech probability (0 to 1) for one 512-sample float32 frame."""
        x = self._torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32))
        return float(self._model(x, SAMPLE_RATE).item())

    def reset(self) -> None:
        self._model.reset_states()


class EnergyVAD:
    """Fallback if silero-vad isn't installed: loudness-based, like Phase 1."""

    def __init__(self, threshold: float = 0.01) -> None:
        self.threshold = threshold

    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
        return 1.0 if rms > self.threshold else 0.0

    def reset(self) -> None:
        pass


def load_vad() -> SileroVAD | EnergyVAD:
    try:
        return SileroVAD()
    except Exception as e:  # missing package, model load failure, etc.
        print(f"[vad] Silero VAD unavailable ({e}); falling back to loudness detection")
        return EnergyVAD()
