"""Whisper word bias (stella/bias.py) and starting Whisper during a pause (early transcription)."""

import queue
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella import bias  # noqa: E402
from stella.listener import Listener, Segmenter  # noqa: E402
from stella.modes import early_seconds  # noqa: E402
from stella.stt import EarlyTranscriber  # noqa: E402
from test_handsfree import EnergyVAD, drain, feed, frames  # noqa: E402


# ---------- word bias ----------

def test_config_words_in_order():
    cfg = {"stt": {"hotwords": "Stella", "extra_words": ["Marco", "Event Horizon"]},
           "assistant": {"user_name": "Sam"}, "wake": {"names": ["Stella"]},
           "tools": {"apps": {"my notes": "C:/x.txt"}, "pulsar": {"enabled": True},
                     "weather": {"location": "Springfield, IL"}}}
    hot = bias.build(bias.config_words(cfg))
    assert hot == "Stella, Sam, Marco, Event Horizon, my notes, Pulsar, Springfield"


def test_coordinates_and_off_pulsar_left_out():
    cfg = {"tools": {"pulsar": {"enabled": False}, "weather": {"location": "39.78, -89.65"}}}
    assert bias.build(bias.config_words(cfg)) == "Stella"


def test_apps_cleaned_skipped_and_capped():
    apps = ["Roblox Studio (x64)", "Microsoft Edge", "Discord", "discord", "Notepad",
            "Some Very Long Application Name With Words", "Singularity 1.2.3"]
    hot = bias.build(["Stella"], apps)
    assert hot == "Stella, Roblox Studio, Discord, Singularity"
    many = [f"App{i:03d}" for i in range(500)]
    capped = bias.build(["Stella"], many, max_chars=60)
    assert len(capped) <= 60 and capped.startswith("Stella, App000")


def test_own_words_never_dropped_for_apps():
    hot = bias.build(["Stella", "Marco"], ["Aaaaaaaaaaaaaaaaaaaa"] * 1, max_chars=18)
    assert hot == "Stella, Marco"


# ---------- early transcription ----------

def test_segment_peeks_once_per_pause():
    seg = Segmenter(EnergyVAD(0.01), silence_seconds=0.6, early_seconds=0.25)
    pattern = frames(0.2, False) + frames(0.6, True) + frames(0.35, False) + frames(0.5, True) + frames(0.7, False)
    out = [r for r in (seg.feed(f) for f in pattern) if r]
    kinds = [k for k, _ in out]
    assert kinds == ["early", "early", "done"]          # a peek at each pause, then the real thing
    last_peek, done = out[1][1], out[2][1]
    assert np.array_equal(done[: len(last_peek)], last_peek)   # finished audio = peek + silence


def test_no_peek_when_off():
    seg = Segmenter(EnergyVAD(0.01), silence_seconds=0.6)
    out = [r for r in (seg.feed(f) for f in frames(0.6, True) + frames(0.7, False)) if r]
    assert [k for k, _ in out] == ["done"]


def test_listener_sends_early_then_command():
    q = queue.Queue()
    lis = Listener(q, EnergyVAD(0.01), None, silence_seconds=0.6, early_seconds=0.25)
    lis.capture(timeout=5.0)
    feed(lis, frames(0.6, True) + frames(0.8, False))
    kinds = [k for k, _ in drain(q)]
    assert kinds == ["early", "command"]


class CountingSTT:
    def __init__(self):
        self.calls = 0

    def transcribe(self, audio):
        self.calls += 1
        return f"heard {len(audio)}"


def test_early_guess_reused_when_he_was_done():
    stt = CountingSTT()
    ears = EarlyTranscriber(stt)
    said = np.ones(8000, dtype=np.float32)
    ears.start(said)
    final = np.concatenate([said, np.zeros(4000, dtype=np.float32)])
    assert ears.transcribe(final) == "heard 8000" and stt.calls == 1 and ears.hits == 1


def test_early_guess_dropped_when_audio_differs():
    stt = CountingSTT()
    ears = EarlyTranscriber(stt)
    ears.start(np.ones(8000, dtype=np.float32))
    other = np.full(12000, 0.5, dtype=np.float32)
    assert ears.transcribe(other) == "heard 12000" and ears.hits == 0


def test_early_seconds_from_config():
    assert early_seconds({"audio": {"silence_seconds": 0.6}}) == 0.24
    assert early_seconds({"audio": {"silence_seconds": 0.2}}) == 0.15
    assert early_seconds({"stt": {"early_transcribe": False}}) is None


# ---------- brain sized to the graphics card ----------

from stella import gpucheck  # noqa: E402


def test_pick_brain_by_graphics_memory():
    assert gpucheck.pick_brain(None) == "qwen3:8b"          # can't tell: the old default
    assert gpucheck.pick_brain(12282) == "qwen3:8b"         # RTX 4080 Laptop
    assert gpucheck.pick_brain(8192) == "qwen3:4b"
    assert gpucheck.pick_brain(16384) == "qwen3:14b"


def test_named_model_left_alone():
    assert gpucheck.resolve_brain({"model": "llama3.1:8b"}) == "llama3.1:8b"


def test_auto_falls_back_to_a_downloaded_tier(monkeypatch):
    monkeypatch.setattr(gpucheck, "gpu_memory_mb", lambda: (1000, 24576))
    monkeypatch.setattr(gpucheck, "downloaded_models", lambda url: ["qwen3:8b", "nomic-embed-text"])
    assert gpucheck.resolve_brain({"model": "auto"}) == "qwen3:8b"     # wants 14b, only has 8b
    monkeypatch.setattr(gpucheck, "downloaded_models", lambda url: None)  # Ollama not up yet
    assert gpucheck.resolve_brain({"model": "auto"}) == "qwen3:14b"
