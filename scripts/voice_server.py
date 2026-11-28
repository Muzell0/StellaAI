"""A tiny local voice server for Chatterbox. Stella starts this for you (tts.engine: chatterbox).

It runs in its OWN venv (.venv-voice), because Chatterbox pins old versions of torch and
transformers that would break Stella's main venv. Setup: docs/VOICES.md

    POST /v1/audio/speech   {"input": "text", "exaggeration": 0.5, "cfg_weight": 0.5,
                             "voice": "C:/path/clip.wav" (optional, overrides the startup voice)}  -> WAV
    GET  /health            200 once the model is loaded

Run it by hand to test:
    .venv-voice\\Scripts\\python scripts\\voice_server.py --model turbo
Only listens on 127.0.0.1. No Stella imports on purpose: this file must work in the other venv.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np


def to_wav(audio: np.ndarray, sr: int) -> bytes:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


class ChatterboxEngine:
    def __init__(self, model: str, device: str, voice: str | None) -> None:
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            print("[voice server] CUDA not available in this venv; using CPU (slow). See docs/VOICES.md", flush=True)
            device = "cpu"
        if model == "turbo":
            from chatterbox.tts_turbo import ChatterboxTurboTTS as Model
        else:
            from chatterbox.tts import ChatterboxTTS as Model
        self.turbo = model == "turbo"
        self.model = Model.from_pretrained(device=device)
        self.sr = int(self.model.sr)
        self.voices = {None: self.model.conds}   # built-in voice, plus any clip we've cloned
        self.current = None
        self.default = voice or None
        self.lock = threading.Lock()  # one generation at a time on the GPU
        if voice:
            self._use(voice)

    def _use(self, voice: str | None) -> None:
        """Switch voices. Cloning a clip is slow-ish, so each one is only done once."""
        if voice not in self.voices:
            self.model.prepare_conditionals(voice)
            self.voices[voice] = self.model.conds
        self.model.conds = self.voices[voice]
        self.current = voice

    def speak(self, text: str, exaggeration: float, cfg_weight: float, temperature: float,
              voice: str | None = None) -> np.ndarray:
        kw = {"temperature": temperature}
        if not self.turbo:  # Turbo ignores these and warns about them
            kw.update(exaggeration=exaggeration, cfg_weight=cfg_weight)
        with self.lock:
            want = voice or self.default
            if want != self.current:
                self._use(want)
            wav = self.model.generate(text, **kw)
            if hasattr(wav, "detach"):
                wav = wav.detach().cpu().numpy()
            # Hand cached GPU memory back after every clip. Long clips grow PyTorch's cache, and on a
            # full 12GB card Windows then spills to system RAM, which makes every clip after it crawl.
            free_vram()
        return np.asarray(wav, dtype=np.float32).reshape(-1)


def free_vram() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def vram_note() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f", {torch.cuda.memory_reserved() / 2**30:.1f} GB VRAM"
    except Exception:
        pass
    return ""


class FakeEngine:
    """For tests: a short tone, no model needed."""
    sr = 24000

    def speak(self, text, exaggeration, cfg_weight, temperature, voice=None):
        self.last_voice = voice
        t = np.arange(int(self.sr * 0.05 * max(1, len(text.split())))) / self.sr
        return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def serve(engine, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/health"):
                return self._send(200, json.dumps({"ok": True, "sample_rate": engine.sr}).encode(), "application/json")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if not self.path.startswith("/v1/audio/speech"):
                return self._send(404, b"not found", "text/plain")
            try:
                n = min(int(self.headers.get("Content-Length") or 0), 100_000)
                req = json.loads(self.rfile.read(n) or b"{}")
                text = str(req.get("input", "")).strip()[:2000]
                if not text:
                    return self._send(400, b'{"error":"no input"}', "application/json")
                t0 = time.perf_counter()
                audio = engine.speak(text, float(req.get("exaggeration", 0.5)),
                                     float(req.get("cfg_weight", 0.5)), float(req.get("temperature", 0.8)),
                                     voice=req.get("voice") or None)
                took = time.perf_counter() - t0
                secs = len(audio) / float(engine.sr)
                print(f"[voice server] {len(text)} chars -> {secs:.1f}s of speech in {took:.2f}s "
                      f"({secs / max(took, 1e-6):.1f}x real time{vram_note()})", flush=True)
                self._send(200, to_wav(audio, engine.sr), "audio/wav")
            except Exception as e:
                print(f"[voice server] error: {e}", flush=True)
                self._send(500, json.dumps({"error": str(e)}).encode(), "application/json")

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.daemon_threads = True
    return httpd


def main() -> int:
    ap = argparse.ArgumentParser(description="Chatterbox voice server for Stella")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--model", choices=["turbo", "standard"], default="turbo")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--voice", default=None, help="a ~10 second WAV to clone (optional)")
    ap.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    print(f"[voice server] loading Chatterbox ({a.model}) on {a.device}...", flush=True)
    engine = FakeEngine() if a.fake else ChatterboxEngine(a.model, a.device, a.voice)
    httpd = serve(engine, a.port)
    print(f"[voice server] ready on http://127.0.0.1:{a.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
