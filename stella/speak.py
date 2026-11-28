"""Text-to-speech with a two-stage pipeline so Stella talks with no gaps.

    sentence queue --> [synth thread] --> audio queue --> [playback thread] --> one open stream --> speakers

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


def apply_pronunciations(text: str, pronounce: dict | None, kokoro: bool = True) -> str:
    """Fix how she says specific words (tts.pronounce in config).

    A value in slashes is exact phonemes for Kokoro, like "Angelo": "/ˈanʤəlˌQ/" (sent as
    Kokoro's [word](/phonemes/) override). Anything else is a sound-it-out respelling, like
    "Zettlab": "Zet lab", which works with every voice.
    """
    import re

    for word, how in (pronounce or {}).items():
        how = str(how).strip()
        if not word or not how:
            continue
        pattern = re.compile(rf"(?<![\w\[]){re.escape(str(word))}(?![\w\]])", re.I)
        if how.startswith("/") and how.endswith("/") and len(how) > 2:
            if not kokoro:
                continue  # other voices can't read phonemes
            text = pattern.sub(lambda m: f"[{m.group(0)}]({how})", text)
        else:
            text = pattern.sub(how, text)
    return text


class Speaker:
    def __init__(self, tts_cfg: dict, audio_cfg: dict) -> None:
        self.engine_name = tts_cfg.get("engine", "kokoro")
        self.pronounce = tts_cfg.get("pronounce") or {}
        self.output_device = audio_cfg.get("output_device")
        # Optional silence before the first chunk of each reply. Not normally needed now that
        # the output stream stays open, but some Bluetooth headsets still like a moment.
        self.lead_in = float(tts_cfg.get("lead_in_seconds", 0.0))
        pauses = tts_cfg.get("pauses", {}) or {}
        self.pause_sentence = float(pauses.get("sentence", 0.22))
        self.pause_clause = float(pauses.get("comma", 0.10))
        self.pause_split = float(pauses.get("split", 0.02))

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
        self._audio_q: queue.Queue[tuple[np.ndarray, int, str]] = queue.Queue()
        self._out = None

        if self.backend is not None:
            if not self.backend.direct:
                from .player import AudioOut  # only voice output needs the audio device

                self._out = AudioOut(self.backend.sample_rate, device=self.output_device)
                self._out.start()
                threading.Thread(target=self._play_worker, daemon=True).start()
            threading.Thread(target=self._synth_worker, daemon=True).start()

    def say(self, text: str) -> None:
        text = clean_for_speech(text)
        if text and self.pronounce:
            text = apply_pronunciations(text, self.pronounce, kokoro=self.engine_name == "kokoro")
        if text and self.backend is not None:
            self._text_q.put(text)

    def chime(self, kind: str) -> None:
        """Play a UI sound ("wake" or "sleep") right away. Silent in text-only mode."""
        if self._out is None:
            return
        from . import sounds

        sr = self.backend.sample_rate
        audio = sounds.wake_chime(sr) if kind == "wake" else sounds.sleep_chime(sr)
        self._out.play(audio)

    @property
    def level(self) -> float:
        """How loud her voice is right now (0 when silent)."""
        return float(getattr(self._out, "level", 0.0)) if self._out is not None else 0.0

    def wait(self) -> None:
        """Block until everything queued has been spoken."""
        self._text_q.join()
        self._audio_q.join()
        if self._out is not None:
            self._out.wait()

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
                        self._audio_q.put((audio, self.backend.sample_rate, text))
            except Exception as e:
                print(f"\n[tts] error: {e}")
            finally:
                self._text_q.task_done()

    def _play_worker(self) -> None:
        from .player import pause_after, trim_silence

        while True:
            audio, sr, text = self._audio_q.get()
            try:
                audio = trim_silence(audio, sr)
                gap = pause_after(text, self.pause_sentence, self.pause_clause, self.pause_split)
                parts = [audio, np.zeros(int(sr * gap), dtype=np.float32)]
                if self.lead_in > 0 and self._out.is_idle():
                    parts.insert(0, np.zeros(int(sr * self.lead_in), dtype=np.float32))
                self._fire_first_audio()
                self._out.play(np.concatenate(parts))
            except Exception as e:
                print(f"\n[audio] playback error: {e}")
            finally:
                self._audio_q.task_done()
