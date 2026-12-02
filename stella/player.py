"""Gapless audio output + natural pauses between chunks.

Old way: every sentence opened the audio device, played, and closed it. Each open has its own
startup delay (worse with virtual devices like SteelSeries Sonar), so sentences had dead air
between them and short clips could get swallowed.

New way: ONE output stream stays open for the whole session. Clips get queued into it back to
back. Kokoro's own leading/trailing silence is trimmed, and we add our own pause that matches
the punctuation, like a person breathing:

    "...can't escape."  -> sentence pause
    "...a wild one,"     -> short comma pause
    "...regions in space" (mid-sentence split) -> almost none
"""

from __future__ import annotations

import collections
import re
import threading
import time

import numpy as np

_SENTENCE_END = re.compile(r"""[.!?]["')\]]*$""")
_CLAUSE_END = re.compile(r"""[,;:]["')\]]*$""")


def trim_silence(audio: np.ndarray, sr: int, threshold: float = 0.004, keep: float = 0.02) -> np.ndarray:
    """Cut the quiet bits at the start and end of a clip, keeping a few ms so soft sounds survive."""
    loud = np.flatnonzero(np.abs(audio) > threshold)
    if loud.size == 0:
        return audio
    pad = int(sr * keep)
    start = max(0, loud[0] - pad)
    end = min(len(audio), loud[-1] + pad + 1)
    return audio[start:end]


def shorten_gaps(audio: np.ndarray, sr: int, max_gap: float = 0.55, threshold: float = 0.006,
                 frame: float = 0.02) -> np.ndarray:
    """Cut any silence inside a clip down to max_gap. Neural voices sometimes leave a 2 or 3 second
    hole mid-sentence; a natural pause is well under a second, so anything longer is a glitch."""
    f = max(1, int(sr * frame))
    n = len(audio) // f
    if n < 3:
        return audio
    quiet = np.sqrt(np.mean(audio[: n * f].reshape(n, f) ** 2, axis=1)) < threshold
    keep_frames = int(max_gap / frame)
    parts, i = [], 0
    while i < n:
        j = i
        while j < n and quiet[j] == quiet[i]:
            j += 1
        if quiet[i] and j - i > keep_frames:
            half = keep_frames // 2       # keep the edges of the pause so the cut sounds natural
            parts.append(audio[i * f:(i + half) * f])
            parts.append(audio[(j - (keep_frames - half)) * f:j * f])
        else:
            parts.append(audio[i * f:j * f])
        i = j
    parts.append(audio[n * f:])
    return np.concatenate(parts) if parts else audio


def pause_after(text: str, sentence: float, clause: float, split: float) -> float:
    """How long to pause after this chunk, based on how it ends."""
    text = text.rstrip()
    if _SENTENCE_END.search(text):
        return sentence
    if _CLAUSE_END.search(text):
        return clause
    return split


class AudioOut:
    """One always-open output stream. Call play() to queue audio; it plays with no gaps."""

    def __init__(self, sample_rate: int, device=None) -> None:
        self.src_rate = sample_rate
        self.rate = sample_rate
        self.device = device
        self._chunks: collections.deque[np.ndarray] = collections.deque()
        self._cur: np.ndarray | None = None
        self._pos = 0
        self._lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        self._stream = None
        self.level = 0.0  # loudness of what's playing right now (the web page's orb reacts to it)
        self.tap = None   # tap(audio, rate): sees everything sent to the speakers (the echo canceller)
        # Which text is playing, so a cut-off reply knows how far she got.
        self._tags: collections.deque = collections.deque()   # tag for each queued chunk
        self._cur_tag = None
        self.done_tags: list[str] = []

    def start(self) -> None:
        import sounddevice as sd

        def open_at(rate):
            s = sd.OutputStream(samplerate=rate, channels=1, dtype="float32", device=self.device,
                                callback=self._callback, latency="low")
            s.start()
            return s

        try:
            self._stream = open_at(self.src_rate)
        except Exception:
            # Some devices only accept their native rate (usually 48000). Resample to fit.
            native = int(sd.query_devices(self.device, "output")["default_samplerate"])
            self._stream = open_at(native)
            self.rate = native

    def play(self, audio: np.ndarray, tag: str | None = None) -> None:
        audio = np.asarray(audio, dtype=np.float32).ravel()
        if self.rate != self.src_rate and len(audio):
            n = int(round(len(audio) * self.rate / self.src_rate))
            audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
        with self._lock:
            self._chunks.append(audio)
            self._tags.append(tag)
            self._idle.clear()

    def cut(self, fade: float = 0.03) -> tuple[str | None, float]:
        """Stop right now, with a tiny fade so it doesn't click. Returns the text that was playing and
        how far into it she got (0 to 1)."""
        with self._lock:
            tag, frac = self._cur_tag, 0.0
            if self._cur is not None and len(self._cur):
                frac = self._pos / len(self._cur)
                n = min(int(self.rate * fade), len(self._cur) - self._pos)
                tail = self._cur[self._pos:self._pos + n] * np.linspace(1.0, 0.0, n, dtype=np.float32)
                self._cur, self._pos, self._cur_tag = tail.astype(np.float32), 0, None
            self._chunks.clear()
            self._tags.clear()
            if self._cur is None:
                self._idle.set()
        return tag, frac

    def reset_tags(self) -> None:
        with self._lock:
            self.done_tags = []

    def is_idle(self) -> bool:
        return self._idle.is_set()

    def wait(self) -> None:
        """Block until everything queued has finished playing."""
        self._idle.wait()
        if self._stream is not None:
            time.sleep(float(self._stream.latency) + 0.02)  # let the last buffer leave the speakers

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _fill(self, frames: int) -> np.ndarray:
        out = np.zeros(frames, dtype=np.float32)
        i = 0
        with self._lock:
            while i < frames:
                if self._cur is None:
                    if not self._chunks:
                        break
                    self._cur = self._chunks.popleft()
                    self._cur_tag = self._tags.popleft() if self._tags else None
                    self._pos = 0
                n = min(frames - i, len(self._cur) - self._pos)
                out[i:i + n] = self._cur[self._pos:self._pos + n]
                i += n
                self._pos += n
                if self._pos >= len(self._cur):
                    if self._cur_tag:
                        self.done_tags.append(self._cur_tag)
                    self._cur, self._cur_tag = None, None
            if self._cur is None and not self._chunks:
                self._idle.set()
        self.level = float(np.sqrt(np.mean(out * out))) if frames else 0.0
        return out

    def _callback(self, outdata, frames, time_info, status) -> None:
        out = self._fill(frames)
        outdata[:, 0] = out
        if self.tap is not None:
            try:
                self.tap(out, self.rate)
            except Exception:
                pass
