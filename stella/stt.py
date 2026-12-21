"""Speech-to-text with faster-whisper (Whisper, but way faster on Nvidia GPUs)."""

from __future__ import annotations

import numpy as np

# Whisper sometimes "hears" these in silence or noise. Drop them.
_HALLUCINATIONS = {
    "", "you", "thank you", "thanks for watching", "thanks for watching!", "bye", "uh", "um",
    "thanks", "thank you so much", "so", "okay",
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
        # Words Whisper should expect, so it hears "Stella" instead of "Estelle" or "stellar".
        self.hotwords = cfg.get("hotwords", "Stella") or None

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
        kwargs = dict(
            language=self.language,
            beam_size=1,                      # fastest; accuracy is still great for commands
            vad_filter=True,                  # skip silent parts
            condition_on_previous_text=False,
        )
        if self.hotwords:
            kwargs["hotwords"] = self.hotwords
        try:
            segments, _ = self.model.transcribe(audio, **kwargs)
        except TypeError:  # older faster-whisper without hotwords
            kwargs.pop("hotwords", None)
            segments, _ = self.model.transcribe(audio, **kwargs)
        text = " ".join(s.text.strip() for s in segments if keep_segment(s)).strip()
        return "" if text.lower().strip(" .!?,") in _HALLUCINATIONS else text


def keep_segment(seg) -> bool:
    """Drop what Whisper itself thinks is probably not speech (a mumble, a fan, a door) and
    that it's also unsure about. Real but quiet speech still gets through."""
    no_speech = getattr(seg, "no_speech_prob", 0.0) or 0.0
    logprob = getattr(seg, "avg_logprob", 0.0) or 0.0
    return not (no_speech > 0.6 and logprob < -1.0)


class EarlyTranscriber:
    """Starts Whisper on what he's said so far the moment he pauses (the listener's "early" event),
    while the listener waits out the rest of silence_seconds to be sure he's done. If he was done,
    the finished recording is that same audio plus silence, so the text is already (nearly) ready.
    If he kept talking, the guess is thrown away and a newer one starts at his next pause.

    One background worker, so guesses never pile up on the GPU."""

    def __init__(self, stt) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.stt = stt
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt-early")
        self._audio: np.ndarray | None = None
        self._job = None
        self.hits = 0

    def start(self, audio: np.ndarray) -> None:
        self._audio = audio
        self._job = self._pool.submit(self.stt.transcribe, audio)

    def clear(self) -> None:
        self._audio, self._job = None, None

    def transcribe(self, audio: np.ndarray) -> str:
        """The text for a finished recording: the early guess if it covers all of his speech in it
        (the rest is just trailing silence), otherwise a fresh transcription."""
        early, job = self._audio, self._job
        self.clear()
        if (early is not None and job is not None and len(audio) >= len(early)
                and np.array_equal(audio[: len(early)], early)):
            try:
                text = job.result()
                self.hits += 1
                return text
            except Exception:
                pass                     # fall through and try again the normal way
        return self.stt.transcribe(audio)
