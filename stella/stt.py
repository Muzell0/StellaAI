"""Speech-to-text with faster-whisper (Whisper, but way faster on Nvidia GPUs)."""

from __future__ import annotations

import numpy as np

# Whisper sometimes "hears" these in silence or noise. Drop them.
_HALLUCINATIONS = {
    "", "you", "thank you.", "thank you", "thanks for watching!", "thanks for watching.",
    "bye.", ".", "uh", "um",
}


def _cuda_device_count() -> int:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count()
    except Exception:
        return 0


class Transcriber:
    def __init__(self, cfg: dict) -> None:
        # On Windows, importing torch first loads the CUDA/cuDNN DLLs that faster-whisper needs.
        try:
            import torch  # noqa: F401
        except ImportError:
            pass
        from faster_whisper import WhisperModel

        model_name = cfg.get("model", "small.en")
        device = cfg.get("device", "auto")
        compute = cfg.get("compute_type", "auto")
        self.language = cfg.get("language", "en")

        if device == "auto":
            device = "cuda" if _cuda_device_count() > 0 else "cpu"
        if compute == "auto":
            compute = "float16" if device == "cuda" else "int8"

        try:
            self.model = WhisperModel(model_name, device=device, compute_type=compute)
            self._warmup()  # missing CUDA libraries only show up on the first real run
        except Exception as e:
            if device != "cuda":
                raise
            print(f"[stt] GPU Whisper failed ({e}).\n[stt] Falling back to CPU. "
                  "See README > Troubleshooting to get GPU working.")
            device, compute = "cpu", "int8"
            self.model = WhisperModel(model_name, device=device, compute_type=compute)
            self._warmup()

        self.device = device
        self.compute_type = compute

    def _warmup(self) -> None:
        segments, _ = self.model.transcribe(np.zeros(16000, dtype=np.float32), language=self.language)
        list(segments)

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=1,                      # fastest; accuracy is still great for commands
            vad_filter=True,                  # skip silent parts
            condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        return "" if text.lower() in _HALLUCINATIONS else text
