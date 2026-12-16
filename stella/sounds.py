"""Little UI sounds, generated in code so there are no audio files to ship.

    wake     - two soft rising notes: "I'm listening"
    sleep    - two soft falling notes: "nevermind, going back to waiting"
    ding     - one warm bell: a timer or alarm went off (plays before she says so)
    miss     - one soft low blip: "didn't catch that" / "something went wrong"
    thinking - a quiet breathing shimmer that loops while a reply is slow to start

Everything goes through her one output stream, so the echo canceller hears these as her
own sound, the same as her voice, and they can't cut her off or be mistaken for him.
"""

from __future__ import annotations

import threading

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


def _taper(audio: np.ndarray, sr: int, seconds: float = 0.012) -> np.ndarray:
    """Fade the very start and end to exactly zero so nothing clicks."""
    n = min(len(audio) // 2, max(1, int(sr * seconds)))
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    audio = audio.copy()
    audio[:n] *= ramp
    audio[-n:] *= ramp[::-1]
    return audio


def ding(sr: int, vol: float = 0.2) -> np.ndarray:
    """A timer or alarm went off: one warm bell (C6 with a soft fifth on top), about 0.7 s."""
    dur = 0.7
    t = np.arange(int(sr * dur)) / sr
    wave = (np.sin(2 * np.pi * 1046.5 * t) + 0.35 * np.sin(2 * np.pi * 1568.0 * t)
            + 0.12 * np.sin(2 * np.pi * 2093.0 * t))
    env = np.minimum(1.0, t / 0.006) * np.exp(-t * 5.0)
    return _taper((wave * env * vol / 1.47).astype(np.float32), sr)


def miss(sr: int, vol: float = 0.1) -> np.ndarray:
    """Didn't catch that: one short, soft, low note that slides down a little, about 0.18 s."""
    dur = 0.18
    t = np.arange(int(sr * dur)) / sr
    freq = 520.0 - 120.0 * (t / dur)                    # 520 Hz sliding to 400 Hz
    phase = 2 * np.pi * np.cumsum(freq) / sr
    env = np.sin(np.pi * t / dur) ** 2                  # rises and falls smoothly, zero at both ends
    return _taper((np.sin(phase) * env * vol).astype(np.float32), sr)


def thinking_loop(sr: int, vol: float = 0.05, period: float = 1.6) -> np.ndarray:
    """One cycle of the thinking sound. Played on repeat it's a slow, quiet "breath": two soft high
    tones that swell and fade. It starts and ends at silence, so it loops with no seam or click."""
    n = int(sr * period)
    t = np.arange(n) / sr
    # Whole numbers of cycles per period, so the tones line up exactly at the loop point.
    f1 = round(660.0 * period) / period
    f2 = round(990.0 * period) / period
    wave = np.sin(2 * np.pi * f1 * t) + 0.5 * np.sin(2 * np.pi * f2 * t)
    swell = 0.5 - 0.5 * np.cos(2 * np.pi * t / period)  # 0 -> 1 -> 0 over one period
    return (wave * swell ** 2 * vol / 1.5).astype(np.float32)


class ThinkingCue:
    """Starts the thinking sound only if she's still quiet after `delay` seconds, and stops it the
    moment she starts talking (or the turn ends). Nothing here waits, so it never slows a reply.

        cue.arm()     right after he's done talking (or typing)
        cue.cancel()  her first audio, an interrupt, an error, the end of the turn
    """

    def __init__(self, start, stop, delay: float = 0.8, timer=threading.Timer) -> None:
        self._start, self._stop = start, stop
        self.delay = max(0.0, float(delay))
        self._timer_cls = timer
        self._timer = None
        self._lock = threading.Lock()
        self._armed = False
        self.playing = False

    def arm(self, delay: float | None = None) -> None:
        with self._lock:
            self._cancel_timer()
            self._armed = True
            wait = self.delay if delay is None else max(0.0, float(delay))
            self._timer = self._timer_cls(wait, self._fire)
            self._timer.daemon = True
            self._timer.start()

    def _fire(self) -> None:
        with self._lock:
            if not self._armed or self.playing:
                return
            self.playing = True
            try:
                self._start()
            except Exception as e:
                self.playing = False
                print(f"\n[sound] thinking sound: {e}")

    def cancel(self) -> None:
        with self._lock:
            self._armed = False
            self._cancel_timer()
            if self.playing:
                self.playing = False
                try:
                    self._stop()
                except Exception as e:
                    print(f"\n[sound] thinking sound: {e}")

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
