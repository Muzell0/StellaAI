"""Wake word: how Stella knows you're talking to HER.

Two ways, picked automatically by `wake.mode: auto` in config.yaml:

1. openWakeWord ("oww"): a tiny model trained to hear exactly "Hey Stella". It ignores every
   other word, uses almost no CPU, and is the proper Alexa-style way. Needs a trained model
   file (models/hey_stella.onnx). See docs/WAKE_WORD.md for how to train one.

2. Name check ("name"): every bit of speech goes through Whisper, and if it starts (or ends)
   with "Stella", she answers. No training needed, and you can say it all in one breath:
   "Stella, what time is it?" Used automatically until hey_stella.onnx exists.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

OWW_CHUNK = 1280  # openWakeWord works on 80 ms chunks of 16 kHz int16 audio


class OWWDetector:
    """Wraps openWakeWord. `model` is a path to a .onnx file or a built-in name like 'hey_jarvis'."""

    def __init__(self, model: str, threshold: float = 0.5) -> None:
        import openwakeword
        from openwakeword.model import Model
        from openwakeword.utils import download_models

        self.threshold = threshold
        res = Path(openwakeword.__file__).parent / "resources" / "models"
        if not (res / "melspectrogram.onnx").exists() or not (res / "embedding_model.onnx").exists():
            print("[wake] downloading openWakeWord feature models (one time, a few MB)...")
            download_models(model_names=["hey_jarvis"])  # always grabs the shared feature models too

        is_file = model.endswith(".onnx") or model.endswith(".tflite")
        if not is_file:
            download_models(model_names=[model])
        self._model = Model(wakeword_models=[model], inference_framework="onnx")
        self.name = next(iter(self._model.models.keys()))
        self._buf = np.zeros(0, dtype=np.int16)

    def feed(self, frame: np.ndarray) -> float:
        """Feed float32 audio at 16 kHz; returns the highest score seen in this call."""
        pcm = np.clip(frame * 32767, -32768, 32767).astype(np.int16)
        self._buf = np.concatenate([self._buf, pcm])
        best = 0.0
        while len(self._buf) >= OWW_CHUNK:
            chunk, self._buf = self._buf[:OWW_CHUNK], self._buf[OWW_CHUNK:]
            score = float(self._model.predict(chunk)[self.name])
            best = max(best, score)
        return best

    def reset(self) -> None:
        self._model.reset()
        self._buf = np.zeros(0, dtype=np.int16)


# Words Whisper often hears instead of "Stella".
_DEFAULT_SOUNDALIKES = ["stellar", "stela", "stelle", "estella", "estela", "stellah"]
_GREETINGS = r"(?:hey|hi|hello|yo|ok|okay|oi|ay|aye|alright)"


class NameMatcher:
    """Finds the assistant's name at the start or end of a transcript and strips it off.

        "Hey Stella, what time is it?"  -> "what time is it?"
        "What time is it, Stella?"      -> "What time is it?"
        "Stella."                       -> ""   (name only: she'll chime and listen)
        "I told Stella about it"        -> None (name in the middle: not talking to her)
    """

    def __init__(self, names: list[str]) -> None:
        words = {n.lower().strip() for n in names if n.strip()}
        if "stella" in words:
            words.update(_DEFAULT_SOUNDALIKES)
        alt = "|".join(sorted((re.escape(w) for w in words), key=len, reverse=True))
        self._front = re.compile(rf"^\W*(?:{_GREETINGS}\W+)?(?:{alt})\b\W*(.*)$", re.I | re.S)
        self._back = re.compile(rf"^(.*?)[\s,]+(?:{alt})\W*$", re.I | re.S)

    def match(self, text: str) -> str | None:
        text = text.strip()
        m = self._front.match(text)
        if m:
            return m.group(1).strip()
        m = self._back.match(text)
        if m:
            rest = m.group(1).strip().rstrip(",")
            # Keep the question mark if the name came after it ("what time is it, Stella?")
            if text.endswith("?") and not rest.endswith("?"):
                rest += "?"
            return rest
        return None
