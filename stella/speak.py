"""Text-to-speech with a two-stage pipeline so Stella talks with no gaps.

    sentence queue --> [synth thread] --> audio queue --> [playback thread] --> one open stream --> speakers

While sentence 1 is PLAYING, sentence 2 is already being SYNTHESIZED. That overlap plus
sentence streaming from the brain is what makes Stella start talking almost instantly.
"""

from __future__ import annotations

import queue
import threading

import numpy as np

from .text import clean_for_speech, speakable, voice_tags
from .voices import make_voice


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

        self.backend = make_voice(tts_cfg)   # falls back to Kokoro if the chosen engine can't start
        self.engine_name = getattr(self.backend, "name", "none")
        self.phonemes = bool(getattr(self.backend, "phonemes", False))
        self.tags = frozenset(getattr(self.backend, "tags", ()) or ())   # e.g. {"laugh", "sigh"} for Chatterbox Turbo
        # How to cut replies into chunks. Fast voices (Kokoro): split the first sentence at a comma to
        # start talking sooner. Slower voices (Chatterbox, cloud): whole sentences, short ones bundled,
        # so there are no gaps while the next chunk is still being made.
        fast = bool(getattr(self.backend, "fast", True))
        fs = tts_cfg.get("fast_start", "auto")
        # Every voice starts on a short first clause now: on a slow voice that's the difference
        # between hearing her in ~1.5s and waiting for a whole 170-character sentence to render.
        self.fast_start = True if fs in ("auto", None) else bool(fs)
        bc = tts_cfg.get("bundle_chars", "auto")
        self.bundle_chars = (0 if fast else 110) if bc in ("auto", None) else int(bc)

        self.on_first_audio = None  # optional callback, used for latency timing
        self._text_q: queue.Queue[tuple[str, str, int]] = queue.Queue()
        self._audio_q: queue.Queue[tuple[np.ndarray, int, str, str, int]] = queue.Queue()
        self._out = None
        self._gen = 0              # bumped by interrupt(): anything made for an older reply is dropped
        self.sent: list[str] = []  # this reply's chunks (as written), in order
        self.muted = False         # set by interrupt(), cleared by begin()

        if self.backend is not None:
            if not self.backend.direct:
                from .player import AudioOut  # only voice output needs the audio device

                self._out = AudioOut(self.backend.sample_rate, device=self.output_device)
                self._out.start()
                threading.Thread(target=self._play_worker, daemon=True).start()
            threading.Thread(target=self._synth_worker, daemon=True).start()

    def say(self, text: str) -> None:
        if self.muted:
            return
        original = text
        text = voice_tags(text, self.tags)     # [chuckle] for voices that can, gone for the rest
        text = clean_for_speech(text)
        if text and not self.phonemes:
            text = speakable(text)             # "11:31 PM" -> "eleven thirty-one PM" (Kokoro does this itself)
        if text and self.pronounce:
            text = apply_pronunciations(text, self.pronounce, kokoro=self.phonemes)
        if text and self.backend is not None:
            self.sent.append(original)
            self._text_q.put((text, original, self._gen))

    def begin(self) -> None:
        """A new reply starts: forget which chunks the last one played."""
        self.sent = []
        self.muted = False
        if self._out is not None:
            self._out.reset_tags()

    def interrupt(self) -> tuple[str, list[str]]:
        """He talked over her: stop now. Returns (what she got out loud, the chunks she didn't get to,
        starting with the one she was in the middle of)."""
        self.muted = True
        self._gen += 1
        for q in (self._text_q, self._audio_q):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
                q.task_done()
        tag, frac = self._out.cut() if self._out is not None else (None, 0.0)
        done = list(self._out.done_tags) if self._out is not None else []
        heard = " ".join(done)
        if tag:
            words = tag.split()
            part = " ".join(words[: int(len(words) * frac)])
            if part:
                heard = (heard + " " + part + "...").strip()
        unspoken = self.sent[len(done):]
        return heard, unspoken

    def set_tap(self, fn) -> bool:
        """Let something (the echo canceller) hear everything she plays. False if there's no audio out."""
        if self._out is None:
            return False
        self._out.tap = fn
        return True

    @property
    def output_latency(self) -> float:
        s = getattr(self._out, "_stream", None)
        return float(getattr(s, "latency", 0.0) or 0.0)

    def chime(self, kind: str) -> None:
        """Play a UI sound right away: "wake", "sleep", "ding" (timer/alarm) or "miss" (didn't
        catch that). Silent in text-only mode."""
        if self._out is None:
            return
        from . import sounds

        sr = self.backend.sample_rate
        make = {"wake": sounds.wake_chime, "ding": sounds.ding, "miss": sounds.miss}.get(kind, sounds.sleep_chime)
        self._out.play(make(sr))

    def thinking(self, on: bool, volume: float = 0.05) -> None:
        """Start or stop the quiet "thinking" loop. It shares her one output stream, so the echo
        canceller hears it as her own sound, and it fades out by itself when her reply starts."""
        if self._out is None:
            return
        if on:
            from . import sounds

            key = (self.backend.sample_rate, round(float(volume), 4))
            if getattr(self, "_think_key", None) != key:
                self._think_key, self._think_audio = key, sounds.thinking_loop(key[0], key[1])
            self._out.start_loop(self._think_audio)
        else:
            self._out.stop_loop()

    @property
    def level(self) -> float:
        """How loud her voice is right now (0 when silent)."""
        return float(getattr(self._out, "level", 0.0)) if self._out is not None else 0.0

    def close(self) -> None:
        """Shut down anything the voice started (like the Chatterbox voice server)."""
        if hasattr(self.backend, "close"):
            self.backend.close()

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
            text, original, gen = self._text_q.get()
            try:
                if gen != self._gen:
                    continue                  # she was cut off; this chunk is from the old reply
                if self.backend.direct:
                    self._fire_first_audio()
                    self.backend.speak(text)
                else:
                    audio = self.backend.synth(text)
                    if audio is not None and len(audio) and gen == self._gen:
                        self._audio_q.put((audio, self.backend.sample_rate, text, original, gen))
            except Exception as e:
                print(f"\n[tts] error: {e}")
            finally:
                self._text_q.task_done()

    def _play_worker(self) -> None:
        from .player import pause_after, shorten_gaps, trim_silence

        while True:
            audio, sr, text, original, gen = self._audio_q.get()
            try:
                if gen != self._gen:
                    continue
                audio = shorten_gaps(trim_silence(audio, sr), sr)
                gap = pause_after(text, self.pause_sentence, self.pause_clause, self.pause_split)
                parts = [audio, np.zeros(int(sr * gap), dtype=np.float32)]
                if self.lead_in > 0 and self._out.is_idle():
                    parts.insert(0, np.zeros(int(sr * self.lead_in), dtype=np.float32))
                self._fire_first_audio()
                self._out.play(np.concatenate(parts), tag=original)
            except Exception as e:
                print(f"\n[audio] playback error: {e}")
            finally:
                self._audio_q.task_done()
