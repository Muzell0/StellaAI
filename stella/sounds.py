"""Little UI sounds, generated in code so there are no audio files to ship.

    wake  - two soft rising notes: "I'm listening"
    sleep - two soft falling notes: "nevermind, going back to waiting"
"""

from __future__ import annotations

import numpy as np


def _note(freq: float, dur: float, sr: int, vol: float) -> np.ndarray:
    t = np.arange(int(sr * dur)) / sr
    # A sine plus a quiet octave on top sounds like a soft bell instead of a test tone.
    wave = np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(2 * np.pi * freq * 2 * t)
    attack = np.minimum(1.0, t / 0.008)          # 8 ms fade in, no click
    decay = np.exp(-t * 9.0)                      # bell-like fade out
    return (wave * attack * decay * vol / 1.25).astype(np.float32)


def _sequence(notes: list[float], sr: int, vol: float, step: float = 0.085, ring: float = 0.22) -> np.ndarray:
    total = int(sr * (step * (len(notes) - 1) + ring))
    out = np.zeros(total, dtype=np.float32)
    for i, f in enumerate(notes):
        n = _note(f, ring, sr, vol)
        start = int(sr * step * i)
        out[start:start + len(n)] += n
    return out


def wake_chime(sr: int, vol: float = 0.18) -> np.ndarray:
    return _sequence([880.0, 1318.5], sr, vol)      # A5 -> E6


def sleep_chime(sr: int, vol: float = 0.12) -> np.ndarray:
    return _sequence([1318.5, 880.0], sr, vol)      # E6 -> A5
