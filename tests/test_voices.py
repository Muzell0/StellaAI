"""Voice engines: the HTTP voices against fake servers, the Chatterbox auto-start, and fallbacks.

No real models or internet: scripts/voice_server.py has a --fake mode that returns a tone.
"""

import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import voice_server  # noqa: E402
from stella import voices  # noqa: E402


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def fake_server():
    port = free_port()
    httpd = voice_server.serve(voice_server.FakeEngine(), port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield port
    httpd.shutdown()


def test_wav_round_trip_and_resample():
    tone = (0.3 * np.sin(np.arange(2400) / 10)).astype(np.float32)
    audio, sr = voices.decode_wav(voices.encode_wav(tone, 24000))
    assert sr == 24000 and np.allclose(audio, tone, atol=1e-3)
    assert len(voices.resample(tone, 24000, 48000)) == 4800
    assert len(voices.resample(tone, 48000, 24000)) == 1200


def test_openai_style_server(fake_server):
    v = voices.OpenAIVoice({"base_url": f"http://localhost:{fake_server}/v1", "voice": "x"})
    assert v.sample_rate == 24000
    audio = v.synth("hello there friend")
    assert audio is not None and len(audio) == int(24000 * 0.05 * 3)


def test_chatterbox_uses_a_running_server(fake_server):
    v = voices.ChatterboxVoice({"port": fake_server})
    assert v.proc is None                      # it was already up, so Stella didn't start another
    assert len(v.synth("one two")) > 0


def test_chatterbox_starts_its_own_server():
    port = free_port()
    v = voices.ChatterboxVoice({"port": port, "python": sys.executable, "model": "turbo", "start_timeout": 30,
                                 "server_args": ["--fake"]})
    try:
        assert v.proc is not None and v.proc.poll() is None
        assert len(v.synth("started by Stella")) > 0
    finally:
        v.close()
        v.proc.wait(timeout=10)
    # it really started our script, and with the model we asked for
    assert v.proc.args[1].endswith("voice_server.py") and "turbo" in v.proc.args


def test_chatterbox_without_its_venv_explains_what_to_do(tmp_path):
    with pytest.raises(RuntimeError, match="VOICES.md"):
        voices.ChatterboxVoice({"port": free_port(), "python": str(tmp_path / "nope" / "python.exe")})


def test_elevenlabs(monkeypatch):
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            seen["path"], seen["key"] = self.path, self.headers.get("xi-api-key")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            pcm = (np.ones(2400) * 1000).astype("<i2").tobytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)

    port = free_port()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(voices.ElevenLabsVoice, "API", f"http://127.0.0.1:{port}/v1")

    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match=".env"):
        voices.ElevenLabsVoice({"voice_id": "abc"})
    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk-test")
    v = voices.ElevenLabsVoice({"voice_id": "abc", "stability": 0.4})
    audio = v.synth("Hello")
    httpd.shutdown()
    assert len(audio) == 2400 and abs(audio[0] - 1000 / 32768) < 1e-6
    assert seen["path"].startswith("/v1/text-to-speech/abc/stream?output_format=pcm_24000")
    assert seen["key"] == "sk-test" and seen["body"]["model_id"] == "eleven_flash_v2_5"
    assert seen["body"]["voice_settings"] == {"stability": 0.4}


def test_broken_engine_falls_back_instead_of_going_silent(monkeypatch, tmp_path):
    msgs = []

    class FakeKokoro:
        name, direct, phonemes, sample_rate = "kokoro", False, True, 24000

        def __init__(self, cfg):
            pass

    monkeypatch.setattr(voices, "KokoroVoice", FakeKokoro)
    v = voices.make_voice({"engine": "chatterbox", "chatterbox": {"port": free_port(),
                           "python": str(tmp_path / "missing.exe")}}, say=msgs.append)
    assert isinstance(v, FakeKokoro)
    assert any("chatterbox couldn't start" in m for m in msgs) and any("using kokoro instead" in m for m in msgs)
    assert voices.make_voice({"engine": "none"}, say=msgs.append) is None
    with pytest.raises(ValueError):
        voices._build("banana", {})


def test_chatterbox_can_speak_in_a_cloned_voice(fake_server, tmp_path):
    v = voices.ChatterboxVoice({"port": fake_server})
    clip = tmp_path / "seed.wav"
    assert len(v.say_as("in a different voice", str(clip))) > 0


def test_chatterbox_restarts_a_dead_voice_server():
    port = free_port()
    v = voices.ChatterboxVoice({"port": port, "python": sys.executable, "start_timeout": 30, "server_args": ["--fake"]})
    try:
        first = v.proc
        first.kill()
        first.wait(timeout=10)
        assert len(v.synth("still talking")) > 0        # came back on its own
        assert v.proc is not first and v.proc.poll() is None
    finally:
        v.close()
        v.proc.wait(timeout=10)


def test_fallback_skips_voices_that_are_not_installed(monkeypatch):
    def broken(cfg):
        raise ImportError("No module named 'x'")
    monkeypatch.setattr(voices, "KokoroVoice", broken)
    monkeypatch.setattr(voices, "Pyttsx3Voice", broken)
    msgs = []
    assert voices.make_voice({"engine": "kokoro"}, say=msgs.append) is None
    assert msgs[-1] == "[voice] no voice could start; text only"


# ---------------------------------------------------------------------------- Voice Studio

@pytest.fixture
def fake_voice_studio():
    """A pretend Voice Studio: OpenAI-style speech, but it only knows its own voices."""
    seen = []
    tone = voices.encode_wav((0.2 * np.sin(np.arange(1200) / 8)).astype(np.float32), 24000)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            seen.append(body)
            if body.get("voice") not in ("default", "Stella"):
                msg = json.dumps({"error": {"message": f"Voice '{body.get('voice')}' was not found.",
                                            "code": "voice_not_found"}}).encode()
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(tone)))
            self.end_headers()
            self.wfile.write(tone)

    httpd = ThreadingHTTPServer(("127.0.0.1", free_port()), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1", seen
    httpd.shutdown()


def test_voice_studio_fills_in_its_own_names(fake_voice_studio):
    url, seen = fake_voice_studio
    v = voices.VoiceStudioVoice({"base_url": url, "model": "", "voice": ""})
    assert v.name == "voicestudio" and v.sample_rate == 24000
    assert len(v.synth("hello")) > 0
    assert seen[-1]["model"] == "tts-1" and seen[-1]["voice"] == "default"
    assert seen[-1]["response_format"] == "wav"


def test_voice_studio_uses_her_saved_voice(fake_voice_studio):
    url, seen = fake_voice_studio
    tts = {"engine": "voicestudio", "voicestudio": {"base_url": url},
           "custom_voice": {"voicestudio_voice": "Stella"}}
    v = voices.make_voice(tts, say=lambda m: None)
    assert isinstance(v, voices.VoiceStudioVoice)
    assert seen[-1]["voice"] == "Stella"


def test_voice_studio_explains_what_went_wrong(fake_voice_studio):
    url, _seen = fake_voice_studio
    with pytest.raises(RuntimeError, match="not found"):
        voices.VoiceStudioVoice({"base_url": url, "voice": "Nobody"})
    with pytest.raises(RuntimeError, match="isn't running"):
        voices.VoiceStudioVoice({"base_url": f"http://127.0.0.1:{free_port()}/v1"})


def test_voice_studio_closed_falls_back_to_kokoro(monkeypatch):
    msgs = []

    class FakeKokoro:
        name, direct, phonemes, sample_rate = "kokoro", False, True, 24000

        def __init__(self, cfg):
            pass

    monkeypatch.setattr(voices, "KokoroVoice", FakeKokoro)
    v = voices.make_voice({"engine": "voicestudio",
                           "voicestudio": {"base_url": f"http://127.0.0.1:{free_port()}/v1"}}, say=msgs.append)
    assert isinstance(v, FakeKokoro)
    assert any("open the Voice Studio app" in m for m in msgs)
