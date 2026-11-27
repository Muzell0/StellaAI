"""Microphone input with simple voice-activity detection.

Phase 1 uses an energy-based detector: it measures how loud each 30ms slice of audio is,
starts recording when you get louder than the room, and stops after you've been quiet
for `silence_seconds`. Simple, no extra models, works fine with a decent mic.
(Phase 2 upgrades this to Silero VAD + a wake word.)
"""

from __future__ import annotations

import collections
import queue
import time

import numpy as np
import sounddevice as sd


def _rms(chunk: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(chunk), dtype=np.float64)))


class Microphone:
    def __init__(self, cfg: dict) -> None:
        self.sr = int(cfg.get("sample_rate", 16000))
        self.device = cfg.get("input_device")
        self.threshold = cfg.get("energy_threshold")
        self.silence_seconds = float(cfg.get("silence_seconds", 0.6))
        self.start_timeout = float(cfg.get("start_timeout_seconds", 8))
        self.max_seconds = float(cfg.get("max_record_seconds", 20))
        self.block = int(self.sr * 0.03)  # 30 ms blocks
        self.block_dur = self.block / self.sr

    def calibrate(self, seconds: float = 1.0) -> float:
        """Listen to the room for a second and set the 'you're talking' threshold above it."""
        audio = sd.rec(int(seconds * self.sr), samplerate=self.sr, channels=1,
                       dtype="float32", device=self.device)
        sd.wait()
        noise = _rms(audio)
        self.threshold = max(noise * 3.0, 0.008)
        return self.threshold

    def record_utterance(self) -> np.ndarray | None:
        """Record one thing you say. Returns mono float32 audio at self.sr, or None."""
        if self.threshold is None:
            self.calibrate()

        q: queue.Queue[np.ndarray] = queue.Queue()

        def callback(indata, frames, time_info, status):  # runs on the audio thread
            q.put(indata.copy())

        frames: list[np.ndarray] = []
        # Keep ~300ms of audio from before you started talking so the first word isn't clipped.
        pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=int(0.3 / self.block_dur))
        started = False
        silence = 0.0
        t0 = time.time()

        with sd.InputStream(samplerate=self.sr, channels=1, dtype="float32",
                            blocksize=self.block, device=self.device, callback=callback):
            while True:
                chunk = q.get()
                loud = _rms(chunk) > self.threshold

                if not started:
                    pre_roll.append(chunk)
                    if loud:
                        started = True
                        frames.extend(pre_roll)
                    elif time.time() - t0 > self.start_timeout:
                        return None
                    continue

                frames.append(chunk)
                silence = 0.0 if loud else silence + self.block_dur
                if silence >= self.silence_seconds:
                    break
                if len(frames) * self.block_dur >= self.max_seconds:
                    break

        audio = np.concatenate(frames).flatten()
        if len(audio) < self.sr * 0.3:  # too short to be real speech
            return None
        return audio


def play_audio(audio: np.ndarray, sample_rate: int, device=None) -> None:
    sd.play(audio, sample_rate, device=device)
    sd.wait()
