"""Hands-free listening, with simulated mic audio. No microphone or models needed.

The fake voice detector treats loud frames as speech, so a "conversation" is just a pattern of
loud and quiet 32 ms frames.
"""

import queue
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.listener import CAPTURE, IDLE, WAITING, FRAME_SECONDS, Listener, Segmenter  # noqa: E402
from stella.sounds import sleep_chime, wake_chime  # noqa: E402
from stella.vad import FRAME, EnergyVAD  # noqa: E402
from stella.wake import NameMatcher  # noqa: E402

LOUD = np.full(FRAME, 0.3, dtype=np.float32)
QUIET = np.zeros(FRAME, dtype=np.float32)


def frames(seconds, loud):
    n = int(round(seconds / FRAME_SECONDS))
    return [LOUD if loud else QUIET] * n


def drain(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


def feed(listener, pattern):
    for f in pattern:
        listener.process(f)


# ---------- Segmenter ----------

def test_segment_cut_after_silence_with_preroll():
    seg = Segmenter(EnergyVAD(0.01), silence_seconds=0.6, preroll_seconds=0.3)
    results = [seg.feed(f) for f in frames(0.5, False) + frames(1.0, True) + frames(0.7, False)]
    done = [r for r in results if r]
    assert len(done) == 1 and done[0][0] == "done"
    audio = done[0][1]
    # Includes the speech, about 0.3 s of pre-roll before it, and the 0.6 s of silence after.
    assert 1.6 <= len(audio) / 16000 <= 2.0


def test_segment_timeout_when_nobody_talks():
    seg = Segmenter(EnergyVAD(0.01))
    seg.reset(timeout=1.0)
    results = [seg.feed(f) for f in frames(1.2, False)]
    assert ("timeout", None) in results


def test_tiny_click_is_ignored():
    seg = Segmenter(EnergyVAD(0.01), min_speech_seconds=0.2)
    results = [seg.feed(f) for f in frames(0.07, True) + frames(1.0, False)]
    assert all(r is None for r in results)


# ---------- Listener: name mode ----------

def test_name_mode_emits_segments_then_waits():
    q = queue.Queue()
    lis = Listener(q, EnergyVAD(0.01), None, silence_seconds=0.6)
    lis.idle()
    feed(lis, frames(0.3, False) + frames(1.0, True) + frames(0.7, False))
    ev = drain(q)
    assert [e[0] for e in ev] == ["segment"]
    assert lis.state == WAITING
    # While waiting (thinking / talking), nothing else is reported: she can't hear herself.
    feed(lis, frames(2.0, True) + frames(1.0, False))
    assert drain(q) == []


def test_follow_up_capture_and_timeout():
    q = queue.Queue()
    lis = Listener(q, EnergyVAD(0.01), None, silence_seconds=0.6)
    lis.capture(timeout=1.0)
    feed(lis, frames(0.5, False) + frames(0.8, True) + frames(0.7, False))
    assert [e[0] for e in drain(q)] == ["command"]

    lis.capture(timeout=1.0)
    feed(lis, frames(1.5, False))
    assert drain(q) == [("timeout", None)]


def test_odd_sized_mic_blocks_are_reframed():
    q = queue.Queue()
    lis = Listener(q, EnergyVAD(0.01), None, silence_seconds=0.6)
    lis.idle()
    audio = np.concatenate(frames(0.3, False) + frames(1.0, True) + frames(0.8, False))
    for i in range(0, len(audio), 700):   # 700 isn't a multiple of 512
        lis.process(audio[i:i + 700])
    assert [e[0] for e in drain(q)] == ["segment"]


# ---------- Listener: wake word mode ----------

class FakeWake:
    """Scores 0.9 on the 5th loud frame in a row, like a wake word model recognizing a phrase."""
    name = "hey_stella"

    def __init__(self):
        self.run = 0
        self.resets = 0

    def feed(self, frame):
        self.run = self.run + 1 if np.abs(frame).mean() > 0.1 else 0
        return 0.9 if self.run >= 5 else 0.0

    def reset(self):
        self.run = 0
        self.resets += 1


def test_wake_word_then_command():
    q = queue.Queue()
    wake = FakeWake()
    lis = Listener(q, EnergyVAD(0.01), wake, wake_threshold=0.5, silence_seconds=0.6)
    lis.idle()
    feed(lis, frames(0.5, False) + frames(0.2, True))       # "Hey Stella"
    ev = drain(q)
    assert ev and ev[0][0] == "wake" and ev[0][1] >= 0.5
    assert lis.state == CAPTURE
    feed(lis, frames(0.3, False) + frames(1.0, True) + frames(0.7, False))  # "what time is it"
    assert [e[0] for e in drain(q)] == ["command"]


def test_wake_word_ignores_other_speech():
    q = queue.Queue()
    lis = Listener(q, EnergyVAD(0.01), FakeWake(), wake_threshold=0.5)
    lis.idle()
    # Short bursts of speech (never 5 loud frames in a row) never wake her.
    pattern = []
    for _ in range(20):
        pattern += frames(0.1, True) + frames(0.1, False)
    feed(lis, pattern)
    assert drain(q) == []
    assert lis.state == IDLE


# ---------- name matching (what Whisper hears) ----------

def test_name_matcher():
    m = NameMatcher(["Stella"])
    assert m.match("Hey Stella, what time is it?") == "what time is it?"
    assert m.match("Hey, Stella. Tell me a joke.") == "Tell me a joke."
    assert m.match("What time is it, Stella?") == "What time is it?"
    assert m.match("Stella.") == ""
    assert m.match("Stellar, tell me a joke") == "tell me a joke"   # common mishearing
    assert m.match("I told Stella about it") is None                 # name in the middle
    assert m.match("Hello there") is None
    assert m.match("Goodbye Stella.") == "Goodbye"


def test_name_matcher_custom_names():
    m = NameMatcher(["Nova"])
    assert m.match("Hey Nova, hi") == "hi"
    assert m.match("Stella, hi") is None


# ---------- chimes ----------

def test_chimes_are_short_and_quiet():
    for chime in (wake_chime(24000), sleep_chime(24000)):
        assert 0.2 < len(chime) / 24000 < 0.5
        assert np.abs(chime).max() <= 0.25
        assert abs(chime[0]) < 0.01   # no click at the start


def test_whisper_junk_filter():
    from types import SimpleNamespace as S
    from stella.stt import keep_segment
    assert keep_segment(S(no_speech_prob=0.1, avg_logprob=-0.3))       # clear speech
    assert keep_segment(S(no_speech_prob=0.7, avg_logprob=-0.4))       # quiet but confident
    assert not keep_segment(S(no_speech_prob=0.8, avg_logprob=-1.4))   # mumble / noise


class RampWake:
    """Scores rise to a peak and fall back, like someone saying something wake-word-ish."""
    name = "hey_stella"

    def __init__(self, scores):
        self.scores = list(scores)

    def feed(self, frame):
        return self.scores.pop(0) if self.scores else 0.0

    def reset(self):
        pass


def test_near_miss_reported_once_with_peak():
    q = queue.Queue()
    lis = Listener(q, EnergyVAD(0.01), RampWake([0.05, 0.2, 0.38, 0.3, 0.1, 0.0]),
                   wake_threshold=0.5, near_threshold=0.15)
    lis.idle()
    feed(lis, frames(0.3, False))
    assert drain(q) == [("near", 0.38)]


def test_near_misses_off_by_default():
    q = queue.Queue()
    lis = Listener(q, EnergyVAD(0.01), RampWake([0.2, 0.38, 0.1]), wake_threshold=0.5)
    lis.idle()
    feed(lis, frames(0.2, False))
    assert drain(q) == []


# ---------- mic button: tap again to finish ----------

def test_finish_hands_over_what_was_said():
    q = queue.Queue()
    lis = Listener(q, EnergyVAD(0.01))
    lis.capture(timeout=8.0)
    feed(lis, frames(0.2, False) + frames(0.8, True))      # still talking, no silence yet
    assert q.empty()
    assert lis.finish() is True
    kind, audio = q.get_nowait()
    assert kind == "command" and len(audio) / 16000 >= 0.8
    assert lis.state == WAITING


def test_finish_before_saying_anything_cancels():
    q = queue.Queue()
    lis = Listener(q, EnergyVAD(0.01))
    lis.capture(timeout=8.0)
    feed(lis, frames(0.5, False))
    assert lis.finish() is True
    assert q.get_nowait() == ("timeout", None)


def test_finish_does_nothing_when_not_recording():
    q = queue.Queue()
    lis = Listener(q, EnergyVAD(0.01))
    lis.idle()
    assert lis.finish() is False and q.empty()
