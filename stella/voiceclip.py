"""Her own voice: the reference clip a cloning voice (Chatterbox) copies, and checking it.

A good clip is 8 to 15 seconds of one person talking, clean (no music, no room echo), not
clipped, not whisper-quiet, with the delivery you want her to have: Chatterbox copies how the
clip *sounds*, sass included. This module loads a clip, says what's wrong with it in plain
words, and tidies it up (trims the silence at each end, evens out the volume, mono 24 kHz WAV).

Used by scripts/make_voice.py (record / prep / check) and at boot to warn about a weak clip.
No voice samples ship with Stella: clips live in voices/ and are gitignored.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .voices import ROOT, decode_wav, encode_wav, resample

CLIP_RATE = 24000          # what Chatterbox works at
BEST_SECONDS = (8.0, 15.0)
MIN_SECONDS, MAX_SECONDS = 5.0, 30.0


def resolve(path: str | Path) -> Path:
    """A path from config: relative ones are inside the StellaAI folder (like voices/stella.wav)."""
    p = Path(str(path)).expanduser()
    return p if p.is_absolute() else ROOT / p


def load_clip(path: str | Path) -> tuple[np.ndarray, int]:
    """Mono float32 audio and its sample rate. WAV always works; FLAC/OGG/MP3 work through soundfile."""
    path = Path(path)
    data = path.read_bytes()
    if data[:4] == b"RIFF":
        try:
            return decode_wav(data)
        except Exception:
            pass   # float WAVs and other variants: let soundfile try
    try:
        import soundfile as sf
    except ImportError:
        raise ValueError(f"can't read {path.name}: save it as a WAV, or pip install soundfile") from None
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as e:
        raise ValueError(f"can't read {path.name} as audio ({e})") from None
    return audio.mean(axis=1).astype(np.float32), int(sr)


def _frame_rms(audio: np.ndarray, sr: int, ms: int = 20) -> np.ndarray:
    n = max(1, int(sr * ms / 1000))
    usable = len(audio) // n * n
    if not usable:
        return np.zeros(0, dtype=np.float32)
    frames = audio[:usable].reshape(-1, n)
    return np.sqrt(np.mean(frames * frames, axis=1))


def check_clip(audio: np.ndarray, sr: int) -> list[str]:
    """What's wrong with a clip as a voice to copy, in plain words. Empty list = it's good."""
    problems = []
    seconds = len(audio) / sr if sr else 0.0
    if seconds < MIN_SECONDS:
        problems.append(f"too short ({seconds:.1f} s): give it 8 to 15 seconds of talking")
    elif seconds > MAX_SECONDS:
        problems.append(f"long ({seconds:.0f} s): 8 to 15 seconds is plenty (prep trims it)")
    if sr < 16000:
        problems.append(f"low sample rate ({sr} Hz): record at 24 kHz or more")
    if not len(audio):
        return problems or ["it's empty"]
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-4:
        return problems + ["it's silent"]
    clipped = float(np.mean(np.abs(audio) >= 0.999))
    if clipped > 0.001:
        problems.append("clipped (too loud, it crackles): turn the mic gain down and record again")
    rms = _frame_rms(audio, sr)
    talking = rms[rms > max(0.01, peak * 0.05)]
    if len(talking) == 0 or float(np.median(talking)) < 0.02:
        problems.append("very quiet: move closer to the mic or turn the gain up")
    elif len(rms):
        speech = len(talking) / len(rms)
        if speech < 0.4:
            problems.append("mostly silence: talk through the whole clip (prep trims the ends)")
        floor = float(np.percentile(rms, 10))
        if floor > 0.1 * float(np.median(talking)):
            problems.append("noisy background (fan, music, TV?): record somewhere quieter")
    return problems


def prepare_clip(audio: np.ndarray, sr: int, max_seconds: float = BEST_SECONDS[1]) -> np.ndarray:
    """Tidy a clip for cloning: trim the silence at both ends, cap the length (cut at a pause),
    even out the volume, and convert to mono CLIP_RATE. Returns float32 at CLIP_RATE."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio - float(np.mean(audio)) if len(audio) else audio   # no DC offset
    rms = _frame_rms(audio, sr)
    n = max(1, int(sr * 0.02))
    if len(rms) and float(np.max(rms)) > 0:
        loud = np.where(rms > float(np.max(rms)) * 0.05)[0]
        start = max(0, loud[0] * n - int(0.15 * sr))
        end = min(len(audio), (loud[-1] + 1) * n + int(0.25 * sr))
        audio = audio[start:end]
        rms = _frame_rms(audio, sr)
    limit = int(max_seconds * sr)
    if len(audio) > limit and len(rms):
        # end at the quietest moment in the last few seconds before the limit, not mid-word
        lo, hi = max(0, (limit - 3 * sr) // n), min(len(rms), limit // n)
        cut = (lo + int(np.argmin(rms[lo:hi]))) * n if hi > lo else limit
        audio = audio[: max(cut, int(MIN_SECONDS * sr))]
    audio = resample(audio, sr, CLIP_RATE)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0:
        audio = audio * np.float32(0.89 / peak)      # about -1 dB: loud and even, never clipped
    fade = min(len(audio) // 2, int(0.01 * CLIP_RATE))
    if fade:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        audio[:fade] *= ramp
        audio[-fade:] *= ramp[::-1]
    return audio.astype(np.float32)


def save_clip(audio: np.ndarray, path: str | Path, sr: int = CLIP_RATE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_wav(audio, sr))
    return path


def describe(path: str | Path) -> tuple[str, list[str]]:
    """One line about a clip ("9.8 s, 24000 Hz"), and its problems."""
    audio, sr = load_clip(path)
    return f"{len(audio) / sr:.1f} s, {sr} Hz", check_clip(audio, sr)
