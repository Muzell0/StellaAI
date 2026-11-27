"""Text-to-speech with a two-stage pipeline so Stella talks with no gaps.

    sentence queue --> [synth thread] --> audio queue --> [playback thread] --> speakers

While sentence 1 is PLAYING, sentence 2 is already being SYNTHESIZED. That overlap plus
sentence streaming from the brain is what makes Stella start talking almost instantly.
"""

from __future__ import annotations

import queue
import threading

import numpy as np

from .text import clean_for_speech


class KokoroBackend:
    """Kokoro: an 82M-parameter TTS model that sounds great and runs fast locally."""

    direct = False

    def __init__(self, cfg: dict) -> None:
        from kokoro import KPipeline

        self.voice = cfg.get("voice", "bf_emma")
        self.speed = float(cfg.get("speed", 1.0))
        self.sample_rate = 24000
        self.pipeline = KPipeline(lang_code=cfg.get("lang_code", "b"), repo_id="hexgrad/Kokoro-82M")

    def synth(self, text: str) -> np.ndarray | None:
        parts = []
        for _graphemes, _phonemes, audio in self.pipeline(text, voice=self.voice, speed=self.speed):
            if audio is None:
                continue
            if hasattr(audio, "detach"):  # torch tensor -> numpy
                audio = audio.detach().cpu().numpy()
            parts.append(np.asarray(audio, dtype=np.float32))
        return np.concatenate(parts) if parts else None


class Pyttsx3Backend:
    """Built-in Windows voice. Robotic, but needs zero setup. Good for testing."""

    direct = True  # plays audio itself instead of returning it

    def __init__(self, cfg: dict) -> None:
        self.rate = int(cfg.get("rate", 185))
        self._engine = None  # created inside the worker thread (pyttsx3 is thread-picky)

    def speak(self, text: str) -> None:
        if self._engine is None:
            import pyttsx3
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self.rate)
        self._engine.say(text)
        self._engine.runAndWait()


class Speaker:
    def __init__(self, tts_cfg: dict, audio_cfg: dict) -> None:
        self.engine_name = tts_cfg.get("engine", "kokoro")
        self.output_device = audio_cfg.get("output_device")
        # A bit of silence before each line. Virtual audio devices (SteelSeries Sonar, Bluetooth)
        # can swallow the first fraction of a second while they wake up, which eats short words.
        self.lead_in = float(tts_cfg.get("lead_in_seconds", 0.15))

        if self.engine_name == "kokoro":
            self.backend = KokoroBackend(tts_cfg.get("kokoro", {}))
        elif self.engine_name == "pyttsx3":
            self.backend = Pyttsx3Backend(tts_cfg.get("pyttsx3", {}))
        elif self.engine_name == "none":
            self.backend = None
        else:
            raise ValueError(f"Unknown tts.engine '{self.engine_name}' (use kokoro, pyttsx3, or none)")

        self.on_first_audio = None  # optional callback, used for latency timing
        self._text_q: queue.Queue[str] = queue.Queue()
        self._audio_q: queue.Queue[tuple[np.ndarray, int]] = queue.Queue()

        if self.backend is not None:
            threading.Thread(target=self._synth_worker, daemon=True).start()
            if not self.backend.direct:
                threading.Thread(target=self._play_worker, daemon=True).start()

    def say(self, text: str) -> None:
        text = clean_for_speech(text)
        if text and self.backend is not None:
            self._text_q.put(text)

    def wait(self) -> None:
        """Block until everything queued has been spoken."""
        self._text_q.join()
        self._audio_q.join()

    def _fire_first_audio(self) -> None:
        cb, self.on_first_audio = self.on_first_audio, None
        if cb:
            cb()

    def _synth_worker(self) -> None:
        while True:
            text = self._text_q.get()
            try:
                if self.backend.direct:
                    self._fire_first_audio()
                    self.backend.speak(text)
                else:
                    audio = self.backend.synth(text)
                    if audio is not None and len(audio):
                        self._audio_q.put((audio, self.backend.sample_rate))
            except Exception as e:
                print(f"\n[tts] error: {e}")
            finally:
                self._text_q.task_done()

    def _play_worker(self) -> None:
        from .audio import play_audio  # imported here so text-only mode never needs audio libs

        while True:
            audio, sr = self._audio_q.get()
            try:
                self._fire_first_audio()
                if self.lead_in > 0:
                    audio = np.concatenate([np.zeros(int(sr * self.lead_in), dtype=np.float32), audio])
                play_audio(audio, sr, device=self.output_device)
            except Exception as e:
                print(f"\n[audio] playback error: {e}")
            finally:
                self._audio_q.task_done()
