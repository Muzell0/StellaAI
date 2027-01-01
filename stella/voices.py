"""Stella's voices: swap the engine with one line (tts.engine in config).

    kokoro      local, tiny, instant. The default.
    chatterbox  local, more human, emotion control, can clone a voice from a short clip.
                Runs in its own venv as a small voice server that Stella starts for you
                (Chatterbox pins old versions of torch/transformers that would break Stella's venv).
                Setup: docs/VOICES.md
    elevenlabs  cloud. The best-sounding voices, but needs an API key, internet, and usually a plan.
    openai      any voice server with the common OpenAI-style /v1/audio/speech API
                (Kokoro-FastAPI, Orpheus servers, OpenAI itself, ...).
    voicestudio Voice Studio, the local voice app (port 3900): voices you cloned or designed in it.
                Open the app first; Stella just asks it for speech.
    pyttsx3     the built-in Windows voice. Robotic, zero setup.
    none        text only.

Every voice turns one sentence into float32 audio at its sample_rate. If the engine you picked
can't start, Stella says why and falls back to Kokoro instead of going silent.

Her own voice: tts.custom_voice points each engine at a voice made for her (a reference clip for
Chatterbox to clone, a blended Kokoro voice file, an ElevenLabs voice id, or a Voice Studio voice name). See apply_custom_voice
and docs/VOICES.md ("Her own voice"). Make one with scripts/make_voice.py.
"""

from __future__ import annotations

import io
import os
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ENGINES = ("kokoro", "chatterbox", "elevenlabs", "openai", "voicestudio", "pyttsx3", "none")


def resample(audio: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Good-enough resampling for speech (only used when an engine's rate changes mid-run)."""
    if src == dst or not len(audio):
        return audio.astype(np.float32)
    if dst < src:  # soften what can't survive the lower rate
        k = max(1, int(round(src / dst)))
        audio = np.convolve(audio, np.ones(k) / k, mode="same")
    n = int(round(len(audio) * dst / src))
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data)) as w:
        sr, ch, width, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.readframes(w.getnframes())
    if width == 2:
        audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        audio = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    else:
        raise ValueError(f"unsupported WAV sample width {width}")
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    return audio, sr


def encode_wav(audio: np.ndarray, sr: int) -> bytes:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


# ---------------------------------------------------------------------------- local

class KokoroVoice:
    """Kokoro: an 82M-parameter TTS model that sounds great and runs fast locally."""

    name, direct, phonemes = "kokoro", False, True
    tags: frozenset = frozenset()
    fast = True        # makes a sentence in a blink, so tiny chunks are fine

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


class Pyttsx3Voice:
    """Built-in Windows voice. Robotic, but needs zero setup. Good for testing."""

    name, direct, phonemes = "pyttsx3", True, False
    fast = True
    sample_rate = 24000

    def __init__(self, cfg: dict) -> None:
        import pyttsx3  # noqa: F401  (fail here, at boot, if it isn't installed)

        self.rate = int(cfg.get("rate", 185))
        self._engine = None  # created inside the worker thread (pyttsx3 is thread-picky)

    def speak(self, text: str) -> None:
        if self._engine is None:
            import pyttsx3
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self.rate)
        self._engine.say(text)
        self._engine.runAndWait()


# ---------------------------------------------------------------------------- over HTTP

class _HTTPVoice:
    """Shared bits for voices that live behind an HTTP API."""

    direct, phonemes = False, False
    tags: frozenset = frozenset()       # sounds it can actually make, like "laugh" (see text.voice_tags)
    fast = False                        # each chunk has real startup cost: send bigger chunks
    sample_rate = 24000

    def __init__(self, timeout: float = 60.0) -> None:
        import httpx
        self._http = httpx.Client(timeout=httpx.Timeout(timeout, connect=5.0))

    def _fit(self, audio: np.ndarray, sr: int) -> np.ndarray:
        return resample(audio, sr, self.sample_rate)

    def _probe(self) -> None:
        """Say one word at startup: finds the real sample rate and warms the model up."""
        audio, sr = self._request("Hi.")
        self.sample_rate = sr
        if audio is None or not len(audio):
            raise RuntimeError("the voice server returned no audio")

    def synth(self, text: str) -> np.ndarray | None:
        audio, sr = self._request(text)
        return None if audio is None else self._fit(audio, sr)


class OpenAIVoice(_HTTPVoice):
    """Any server with POST {base_url}/audio/speech (the OpenAI-style TTS API)."""

    name = "openai"

    def __init__(self, cfg: dict) -> None:
        super().__init__(float(cfg.get("timeout", 60)))
        self.url = str(cfg.get("base_url", "http://127.0.0.1:8880/v1")).rstrip("/").replace("://localhost", "://127.0.0.1")
        key_env = cfg.get("api_key_env")
        self.key = (os.getenv(key_env) if key_env else None) or cfg.get("api_key") or ""
        self.body = {"model": cfg.get("model", "tts-1"), "voice": cfg.get("voice", "alloy"),
                     "response_format": "wav", "speed": float(cfg.get("speed", 1.0))}
        self.body.update(cfg.get("extra") or {})   # engine-specific knobs (exaggeration, etc.)
        self._probe()

    def _request(self, text: str):
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        r = self._http.post(f"{self.url}/audio/speech", json={**self.body, "input": text}, headers=headers)
        r.raise_for_status()
        return decode_wav(r.content)


class VoiceStudioVoice(OpenAIVoice):
    """Voice Studio (the local voice app, port 3900): her voice cloned or designed in it.

    It speaks the OpenAI-style API, so this is the openai engine with Voice Studio's address and
    names filled in. voice is the name of a voice saved in Voice Studio ("default" = its own), and
    model "tts-1" means whichever engine is picked in the app (or name one, like omnivoice)."""

    name = "voicestudio"
    DEFAULTS = {"base_url": "http://127.0.0.1:3900/v1", "model": "tts-1", "voice": "default",
                "api_key_env": "OMNIVOICE_API_KEY", "timeout": 180}

    def __init__(self, cfg: dict) -> None:
        import httpx

        cfg = {**self.DEFAULTS, **{k: v for k, v in (cfg or {}).items() if v not in ("", None)}}
        try:
            super().__init__(cfg)
        except httpx.ConnectError:
            raise RuntimeError(f"Voice Studio isn't running (nothing answered at {cfg['base_url']}); "
                               "open the Voice Studio app first") from None
        except httpx.TimeoutException:
            raise RuntimeError("Voice Studio took too long to answer (its model may still be loading; "
                               "try again in a minute)") from None
        except httpx.HTTPStatusError as e:
            raise RuntimeError(f"Voice Studio said no: {_error_text(e.response)}") from None


def _error_text(r) -> str:
    """The readable part of an OpenAI-style error answer."""
    try:
        err = r.json().get("error") or {}
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:200]
    except Exception:
        pass
    return f"HTTP {r.status_code}"


class ElevenLabsVoice(_HTTPVoice):
    """ElevenLabs (cloud). Key goes in .env as ELEVENLABS_API_KEY, never in config files."""

    name = "elevenlabs"
    API = "https://api.elevenlabs.io/v1"

    def __init__(self, cfg: dict) -> None:
        super().__init__(float(cfg.get("timeout", 30)))
        self.key = os.getenv(cfg.get("api_key_env", "ELEVENLABS_API_KEY"), "")
        if not self.key:
            raise RuntimeError("no ElevenLabs key: put ELEVENLABS_API_KEY=... in your .env file")
        self.voice_id = str(cfg.get("voice_id", "") or os.getenv("ELEVENLABS_VOICE_ID", "")).strip()
        if not self.voice_id:
            raise RuntimeError("set tts.elevenlabs.voice_id or tts.custom_voice.elevenlabs_voice_id "
                               "(copy it from the voice's page on elevenlabs.io)")
        self.model = cfg.get("model", "eleven_flash_v2_5")
        self.sample_rate = 24000
        self.settings = {k: float(cfg[k]) for k in ("stability", "similarity_boost", "style", "speed") if k in cfg}
        self._probe()

    def _request(self, text: str):
        r = self._http.post(f"{self.API}/text-to-speech/{self.voice_id}/stream",
                            params={"output_format": "pcm_24000"},
                            headers={"xi-api-key": self.key},
                            json={"text": text, "model_id": self.model, "voice_settings": self.settings or None})
        if r.status_code == 401:
            raise RuntimeError("ElevenLabs rejected the API key")
        if r.status_code == 402 or (r.status_code == 400 and "quota" in r.text.lower()):
            raise RuntimeError("out of ElevenLabs credits for this month")
        r.raise_for_status()
        return np.frombuffer(r.content, dtype="<i2").astype(np.float32) / 32768.0, 24000


class ChatterboxVoice(_HTTPVoice):
    """Chatterbox, served from its own venv by scripts/voice_server.py (Stella starts it)."""

    name = "chatterbox"

    def __init__(self, cfg: dict) -> None:
        super().__init__(float(cfg.get("timeout", 120)))
        self.port = int(cfg.get("port", 8791))
        self.url = f"http://127.0.0.1:{self.port}"
        self.body = {"exaggeration": float(cfg.get("exaggeration", 0.5)),
                     "cfg_weight": float(cfg.get("cfg_weight", 0.5)),
                     "temperature": float(cfg.get("temperature", 0.8))}
        self.proc = None
        self.cfg = cfg
        self._restarts = 0
        # Turbo can laugh, chuckle, sigh, and gasp from tags in the text. The standard model can't.
        self.tags = frozenset(("laugh", "chuckle", "sigh", "gasp")) if str(cfg.get("model", "turbo")) == "turbo" else frozenset()
        clip = str(cfg.get("voice_clip") or "")
        if clip and not (Path(clip) if Path(clip).is_absolute() else ROOT / clip).is_file():
            raise RuntimeError(f"can't find the voice clip {clip} (tts.chatterbox.voice_clip)")
        if not self._alive():
            self._start_server(cfg)
        self._probe()

    def _alive(self) -> bool:
        try:
            return self._http.get(f"{self.url}/health", timeout=1.5).status_code == 200
        except Exception:
            return False

    def _start_server(self, cfg: dict) -> None:
        py = cfg.get("python") or (".venv-voice/Scripts/python.exe" if os.name == "nt" else ".venv-voice/bin/python")
        py = Path(py) if Path(py).is_absolute() else ROOT / py
        if not py.exists():
            raise RuntimeError(f"no Chatterbox venv at {py}. Set it up with docs/VOICES.md")
        clip = str(cfg.get("voice_clip") or "")
        if clip and not Path(clip).is_absolute():
            clip = str(ROOT / clip)
        args = [str(py), str(ROOT / "scripts" / "voice_server.py"), "--port", str(self.port),
                "--model", str(cfg.get("model", "turbo")), "--device", str(cfg.get("device", "cuda"))]
        if clip:
            args += ["--voice", clip]
        args += [str(x) for x in (cfg.get("server_args") or [])]   # extra flags, mostly for testing
        from stella.paths import current
        log = current()
        log.mkdir(parents=True, exist_ok=True)
        self._log = open(log / "voice_server.log", "w", encoding="utf-8")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(args, stdout=self._log, stderr=subprocess.STDOUT, creationflags=flags)
        import atexit
        atexit.register(self.close)   # never leave the voice server running after Stella exits
        deadline = time.time() + float(cfg.get("start_timeout", 240))   # first run downloads the model
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("the Chatterbox voice server crashed on startup (see voice_server.log in her data folder)")
            if self._alive():
                return
            time.sleep(0.5)
        raise RuntimeError("the Chatterbox voice server didn't start in time (see voice_server.log in her data folder)")

    def _request(self, text: str, voice: str | None = None):
        body = {**self.body, "input": text}
        if voice:
            body["voice"] = str(voice)
        r = self._http.post(f"{self.url}/v1/audio/speech", json=body)
        r.raise_for_status()
        return decode_wav(r.content)

    def synth(self, text: str) -> np.ndarray | None:
        try:
            return super().synth(text)
        except Exception:
            # The voice server died (GPU hiccup, killed by hand...). Bring it back once, then retry.
            if self._restarts >= 2 or self._alive():
                raise
            self._restarts += 1
            print("\n[voice] the voice server stopped; restarting it...")
            self.close()
            self._start_server(self.cfg)
            return super().synth(text)

    def say_as(self, text: str, clip: str) -> np.ndarray | None:
        """Speak in the voice cloned from `clip` (used by the voice audition script)."""
        audio, sr = self._request(text, clip)
        return None if audio is None else self._fit(audio, sr)

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()


# ---------------------------------------------------------------------------- her own voice

def apply_custom_voice(tts_cfg: dict, say=print) -> dict:
    """tts.custom_voice, poured into each engine's settings (a new dict; the config isn't changed).

        custom_voice:
          clip: voices/stella.wav         -> chatterbox.voice_clip (the clip it clones)
          kokoro_voice: voices/stella.pt  -> kokoro.voice (a blended voice file)
          elevenlabs_voice_id: abc123     -> elevenlabs.voice_id
          voicestudio_voice: Stella       -> voicestudio.voice (a voice saved in Voice Studio)

    Whatever is set here wins over the engine's own setting, so switching engines keeps her voice
    wherever that engine can do it. A file that isn't there is skipped with a warning, and that
    engine keeps its stock voice: a missing clip never leaves her silent."""
    custom = tts_cfg.get("custom_voice") or {}
    if not isinstance(custom, dict) or not any(str(v or "").strip() for v in custom.values()):
        return tts_cfg
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in tts_cfg.items()}

    def section(name: str) -> dict:
        out[name] = dict(out.get(name) or {})
        return out[name]

    def file_ok(key: str, value: str, kinds: tuple[str, ...]) -> Path | None:
        p = Path(value).expanduser()
        p = p if p.is_absolute() else ROOT / p
        if p.suffix.lower() not in kinds:
            say(f"[voice] tts.custom_voice.{key} should be a {' or '.join(kinds)} file, not {p.name}; "
                "using the stock voice")
            return None
        if not p.is_file():
            say(f"[voice] can't find her custom voice file {p} (tts.custom_voice.{key}); using the stock voice")
            return None
        return p

    clip = str(custom.get("clip") or "").strip()
    if clip:
        p = file_ok("clip", clip, (".wav", ".flac", ".mp3", ".ogg"))
        if p is not None:
            section("chatterbox")["voice_clip"] = str(p)
            if str(tts_cfg.get("engine", "kokoro")).lower() == "chatterbox":
                try:
                    from .voiceclip import describe
                    info, problems = describe(p)
                    for problem in problems:
                        say(f"[voice] her voice clip ({p.name}, {info}) is {problem}")
                except Exception as e:
                    say(f"[voice] couldn't check her voice clip: {e}")
    kokoro = str(custom.get("kokoro_voice") or "").strip()
    if kokoro:
        p = file_ok("kokoro_voice", kokoro, (".pt",))
        if p is not None:
            section("kokoro")["voice"] = str(p)
    eleven = str(custom.get("elevenlabs_voice_id") or "").strip()
    if eleven:
        section("elevenlabs")["voice_id"] = eleven
    studio = str(custom.get("voicestudio_voice") or "").strip()
    if studio:
        section("voicestudio")["voice"] = studio
    return out


# ---------------------------------------------------------------------------- picking one

def planned_tags(tts_cfg: dict) -> frozenset:
    """The sounds the configured voice will be able to make, known before it loads."""
    if str(tts_cfg.get("engine", "kokoro")).lower() == "chatterbox" and \
            str((tts_cfg.get("chatterbox") or {}).get("model", "turbo")) == "turbo":
        return frozenset(("laugh", "chuckle", "sigh", "gasp"))
    return frozenset()


def _build(engine: str, tts_cfg: dict):
    section = tts_cfg.get(engine, {}) or {}
    if engine == "kokoro":
        return KokoroVoice(section)
    if engine == "pyttsx3":
        return Pyttsx3Voice(section)
    if engine == "openai":
        return OpenAIVoice(section)
    if engine == "voicestudio":
        return VoiceStudioVoice(section)
    if engine == "elevenlabs":
        return ElevenLabsVoice(section)
    if engine == "chatterbox":
        return ChatterboxVoice(section)
    if engine == "none":
        return None
    raise ValueError(f"unknown tts.engine '{engine}' (use one of: {', '.join(ENGINES)})")


def make_voice(tts_cfg: dict, say=print):
    """Build the configured voice. If it can't start, fall back to Kokoro, then the Windows voice."""
    tts_cfg = apply_custom_voice(tts_cfg, say=say)
    engine = str(tts_cfg.get("engine", "kokoro")).lower()
    tried = []
    for name in [engine] + [e for e in ("kokoro", "pyttsx3") if e != engine]:
        try:
            voice = _build(name, tts_cfg)
            if tried:
                say(f"[voice] using {name} instead")
            return voice
        except Exception as e:
            tried.append(name)
            say(f"[voice] {name} couldn't start: {e}")
            if name == "none" or engine == "none":
                break
    say("[voice] no voice could start; text only")
    return None
