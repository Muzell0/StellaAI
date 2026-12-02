"""Hearing herself: echo cancelling, and working out whether she can hear herself at all.

Smart speakers (Echo, Nest) can be talked over while they speak because they know exactly what
they're playing, so they subtract it from the mic. Whatever is left over is you. Stella does the
same with WebRTC's echo canceller (AEC3, the one Chrome and Meet use), via the livekit package:

    what she plays  --reference()-->  [echo canceller]  <--clean()--  mic
                                              |
                                              v
                                    mic with her voice removed

It also listens for how much of her voice reaches the mic in the first place (EchoMeter):
headphones leak almost nothing, speakers leak a lot. That decides how sure she has to be before
she lets you cut her off. No setting to flip: plug in headphones and she notices.

If livekit isn't installed everything still works; the mic just isn't cleaned, and barge-in
leans harder on the echo meter and the wake word.
"""

from __future__ import annotations

import collections
import threading

import numpy as np

RATE = 16000
HOP = RATE // 100          # the echo canceller works in exact 10 ms frames
MAX_BACKLOG = 12           # 120 ms of speaker audio waiting for the mic, at most


def resample(audio: np.ndarray, src: int, dst: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).ravel()
    if src == dst or not len(audio):
        return audio
    n = int(round(len(audio) * dst / src))
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def _to_i16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


class EchoMeter:
    """How much of her own voice is getting into the mic, from 0 (headphones) to 1 (loud speakers).

    Works on loudness envelopes in 10 ms steps: when what she's playing gets louder and quieter,
    does the raw mic follow along (at some delay up to 0.5 s)? On speakers it follows closely;
    on headphones the mic only hears the room, which has nothing to do with her voice.
    """

    WINDOW = 150          # judge on the last 1.5 s
    MAX_LAG = 50          # up to 0.5 s of output + input latency
    MIN_ACTIVE = 60       # need ~0.6 s of her actually talking in the window to judge

    def __init__(self) -> None:
        self.ref = collections.deque(maxlen=self.WINDOW + self.MAX_LAG)
        self.mic = collections.deque(maxlen=self.WINDOW + self.MAX_LAG)
        self.coupling: float | None = None   # None until she's said enough to judge
        self._speakers: bool | None = None
        self._n = 0

    def push(self, ref_frame: np.ndarray, mic_frame: np.ndarray) -> None:
        self.ref.append(float(np.sqrt(np.mean(ref_frame.astype(np.float64) ** 2)) + 1e-7))
        self.mic.append(float(np.sqrt(np.mean(mic_frame.astype(np.float64) ** 2)) + 1e-7))
        self._n += 1
        if self._n % 25 == 0:           # re-judge 4 times a second; it's cheap
            self._judge()

    def _judge(self) -> None:
        if len(self.ref) < self.WINDOW:
            return
        ref = np.log(np.array(self.ref))
        mic = np.log(np.array(self.mic))
        active = ref > np.log(0.01)                    # frames where she's actually making sound
        if active[: self.WINDOW].sum() < self.MIN_ACTIVE:
            return
        best = 0.0
        for lag in range(0, self.MAX_LAG, 2):
            r = ref[: len(ref) - lag][-self.WINDOW:]
            m = mic[lag:][-self.WINDOW:]
            if r.std() < 1e-6 or m.std() < 1e-6:
                continue
            best = max(best, float(np.corrcoef(r, m)[0, 1]))
        c = max(0.0, best)
        # Smooth it so one odd moment (a door slam) doesn't flip her behavior.
        self.coupling = c if self.coupling is None else 0.85 * self.coupling + 0.15 * c
        # Stubborn on purpose: when he talks over her, the mic follows him instead of her and the
        # match drops, which would make speakers look like headphones exactly when it matters.
        if self.coupling >= 0.45:
            self._speakers = True
        elif self.coupling <= 0.2:
            self._speakers = False
        elif self._speakers is None:
            self._speakers = True        # in between and never decided: play it safe

    @property
    def speakers(self) -> bool | None:
        """True: her voice is clearly reaching the mic. False: it isn't. None: can't tell yet."""
        return self._speakers


class EchoCanceller:
    """Removes her own voice from the mic. Thread-safe: reference() is fed from the speaker's
    audio callback, clean() from the mic's."""

    def __init__(self, delay_ms: int = 60, noise_suppression: bool = True) -> None:
        from livekit import rtc   # pip install livekit (has wheels for Windows, Mac, Linux and Pi)

        self._rtc = rtc
        self.apm = rtc.AudioProcessingModule(echo_cancellation=True, noise_suppression=noise_suppression,
                                             high_pass_filter=True, auto_gain_control=False)
        self.delay_ms = int(delay_ms)
        self._lock = threading.Lock()
        self._ref = collections.deque(maxlen=RATE * 2 // HOP)   # up to 2 s of 10 ms frames waiting
        self._ref_carry = np.zeros(0, dtype=np.float32)
        self._mic_carry = np.zeros(0, dtype=np.float32)
        self.meter = EchoMeter()
        self.available = True

    def reference(self, audio: np.ndarray, rate: int) -> None:
        """What's going out of the speakers right now (any rate; silence included)."""
        a = np.concatenate([self._ref_carry, resample(audio, rate, RATE)])
        n = len(a) // HOP
        self._ref_carry = a[n * HOP:]
        with self._lock:
            for i in range(n):
                self._ref.append(a[i * HOP:(i + 1) * HOP])
            # The speaker and mic run on separate clocks. If speaker audio piles up waiting for the
            # mic, it would look like a huge delay the canceller can't follow, so keep it shallow.
            while len(self._ref) > MAX_BACKLOG:
                self._ref.popleft()

    def restart(self) -> None:
        with self._lock:
            self._ref.clear()

    def clean(self, block: np.ndarray) -> np.ndarray:
        """Mic audio in (16 kHz float32, any length), the same audio minus her voice out.
        Output comes in whole 10 ms frames, so it can be a few ms behind the input."""
        a = np.concatenate([self._mic_carry, np.asarray(block, dtype=np.float32).ravel()])
        n = len(a) // HOP
        self._mic_carry = a[n * HOP:]
        out = np.empty(n * HOP, dtype=np.float32)
        rtc = self._rtc
        with self._lock:
            for i in range(n):
                mic = a[i * HOP:(i + 1) * HOP]
                ref = self._ref.popleft() if self._ref else np.zeros(HOP, dtype=np.float32)
                self.meter.push(ref, mic)
                rf = rtc.AudioFrame(_to_i16(ref), RATE, 1, HOP)
                self.apm.process_reverse_stream(rf)
                self.apm.set_stream_delay_ms(self.delay_ms)
                mf = rtc.AudioFrame(_to_i16(mic), RATE, 1, HOP)
                self.apm.process_stream(mf)
                out[i * HOP:(i + 1) * HOP] = np.frombuffer(bytes(mf.data), dtype=np.int16) / 32768.0
        return out


class PassThrough:
    """No echo canceller installed: the mic goes through untouched, but the echo meter still runs,
    so she still knows whether she can hear herself."""

    available = False

    def __init__(self) -> None:
        self.meter = EchoMeter()
        self._ref = collections.deque(maxlen=RATE * 2 // HOP)
        self._ref_carry = np.zeros(0, dtype=np.float32)
        self._mic_carry = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()

    def reference(self, audio: np.ndarray, rate: int) -> None:
        a = np.concatenate([self._ref_carry, resample(audio, rate, RATE)])
        n = len(a) // HOP
        self._ref_carry = a[n * HOP:]
        with self._lock:
            for i in range(n):
                self._ref.append(a[i * HOP:(i + 1) * HOP])
            while len(self._ref) > MAX_BACKLOG:
                self._ref.popleft()

    def restart(self) -> None:
        with self._lock:
            self._ref.clear()

    def clean(self, block: np.ndarray) -> np.ndarray:
        a = np.concatenate([self._mic_carry, np.asarray(block, dtype=np.float32).ravel()])
        n = len(a) // HOP
        self._mic_carry = a[n * HOP:]
        with self._lock:
            for i in range(n):
                ref = self._ref.popleft() if self._ref else np.zeros(HOP, dtype=np.float32)
                self.meter.push(ref, a[i * HOP:(i + 1) * HOP])
        return a[: n * HOP]


def make_echo(delay_ms: int = 60):
    try:
        return EchoCanceller(delay_ms=delay_ms)
    except Exception as e:      # livekit missing or broken: still works, just without cleaning
        print(f"[echo] echo canceller unavailable ({e}); talking over her works best with headphones "
              "or the wake word. Fix: pip install livekit")
        return PassThrough()
