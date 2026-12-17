"""The little UI sounds (chimes, ding, miss blip, thinking loop) and when the thinking sound plays.
No audio device needed: the sound card and the timer are both simulated."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella import core  # noqa: E402
from stella import sounds  # noqa: E402
from stella.player import AudioOut  # noqa: E402
from stella.sounds import ThinkingCue  # noqa: E402

SR = 24000


def _edges_are_smooth(a: np.ndarray, ms: float = 3.0, limit: float = 0.01) -> bool:
    n = int(SR * ms / 1000)
    return abs(a[0]) < 1e-3 and abs(a[-1]) < 1e-3 and np.abs(np.diff(a[:n])).max() < limit \
        and np.abs(np.diff(a[-n:])).max() < limit


# ---------------------------------------------------------------- the sounds themselves

def test_ding_and_miss_are_short_quiet_and_click_free():
    d, m = sounds.ding(SR), sounds.miss(SR)
    assert 0.4 < len(d) / SR < 1.0 and 0.1 < len(m) / SR < 0.3
    assert np.abs(d).max() <= 0.25 and np.abs(m).max() <= 0.15
    assert np.abs(d).max() > 0.05 and np.abs(m).max() > 0.03      # but you can still hear them
    assert d.dtype == np.float32 and m.dtype == np.float32
    assert _edges_are_smooth(d) and _edges_are_smooth(m)


def test_thinking_loop_is_very_quiet_and_loops_without_a_seam():
    loop = sounds.thinking_loop(SR)
    assert 1.0 < len(loop) / SR < 2.5
    assert np.abs(loop).max() <= 0.06                              # far quieter than her voice
    assert _edges_are_smooth(loop)
    twice = np.concatenate([loop, loop])
    seam = np.abs(np.diff(twice[len(loop) - 50:len(loop) + 50])).max()
    assert seam < 1e-3                                             # no click where it repeats
    assert np.abs(sounds.thinking_loop(SR, vol=0.02)).max() < np.abs(loop).max()   # volume works


def test_existing_chimes_unchanged():
    for chime in (sounds.wake_chime(SR), sounds.sleep_chime(SR)):
        assert 0.2 < len(chime) / SR < 0.5 and np.abs(chime).max() <= 0.25


# ---------------------------------------------------------------- start/stop timing

class FakeTimer:
    """Like threading.Timer, but it only goes off when the test says so."""
    made: list = []

    def __init__(self, wait, fn):
        self.wait, self.fn, self.cancelled, self.started = wait, fn, False, False
        FakeTimer.made.append(self)

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True

    def fire(self):
        if not self.cancelled:
            self.fn()


def _cue(log, delay=0.8):
    FakeTimer.made = []
    return ThinkingCue(lambda: log.append("on"), lambda: log.append("off"), delay=delay, timer=FakeTimer)


def test_cue_plays_only_after_the_delay_and_stops_once():
    log = []
    cue = _cue(log)
    cue.arm()
    t = FakeTimer.made[-1]
    assert t.started and t.wait == 0.8 and log == []    # nothing yet: still inside the delay
    t.fire()
    assert log == ["on"] and cue.playing
    cue.cancel()
    cue.cancel()                                         # a second stop does nothing
    assert log == ["on", "off"] and not cue.playing


def test_cue_never_plays_when_she_answers_quickly():
    log = []
    cue = _cue(log)
    cue.arm()
    t = FakeTimer.made[-1]
    cue.cancel()                                         # her first word came before the delay
    t.fn()                                               # even a timer that fires late anyway
    assert log == [] and t.cancelled


def test_cue_with_real_timer_does_not_block():
    import threading
    import time
    started = threading.Event()
    cue = ThinkingCue(started.set, lambda: None, delay=0.05)
    t0 = time.perf_counter()
    cue.arm()
    assert time.perf_counter() - t0 < 0.02               # arming returns right away
    assert started.wait(1.0)
    cue.cancel()


# ---------------------------------------------------------------- mixing into the one output stream

def test_loop_plays_quietly_then_gets_out_of_the_way_for_her_voice():
    out = AudioOut(SR)
    loop = sounds.thinking_loop(SR)
    out.start_loop(loop, fade=0.01)
    a = out._fill(SR // 2)
    assert 0 < np.abs(a).max() <= 0.06
    assert out.is_idle()                                 # the loop never makes wait() hang
    assert out.level == 0.0                              # the orb only reacts to her voice
    out.play(np.ones(SR, np.float32) * 0.3, tag="Hi.")
    b = out._fill(SR // 10)
    fade = int(SR * 0.03)
    assert np.allclose(b[fade:], 0.3, atol=1e-6)         # after a 30 ms fade it's only her voice
    assert not out.looping


def test_loop_stops_with_a_tiny_fade_and_cut_stops_it_too():
    out = AudioOut(SR)
    out.start_loop(sounds.thinking_loop(SR), fade=0.001)
    out._fill(SR // 2)
    out.stop_loop(fade=0.03)
    tail = out._fill(SR // 10)
    n = int(SR * 0.03)
    assert np.abs(np.diff(tail[:n])).max() < 0.01        # no click
    assert not tail[n + 1:].any() and not out.looping
    out.start_loop(sounds.thinking_loop(SR), fade=0.001)
    out._fill(SR // 4)
    out.cut()
    out._fill(SR // 10)
    assert not out.looping


def test_loop_never_starts_over_sound_already_playing():
    out = AudioOut(SR)
    out.play(np.ones(SR, np.float32) * 0.3)
    out.start_loop(sounds.thinking_loop(SR))
    assert not out.looping


def test_echo_tap_hears_the_loop():
    out = AudioOut(SR)
    heard = []
    out.start_loop(sounds.thinking_loop(SR), fade=0.001)
    out.tap = lambda audio, rate: heard.append(audio.copy())

    class Buf:
        def __init__(self, n): self.a = np.zeros((n, 1), np.float32)
        def __setitem__(self, k, v): self.a[k] = v
    buf = Buf(SR // 2)
    out._callback(buf, SR // 2, None, None)
    assert heard and np.abs(heard[0]).max() > 0          # her echo canceller knows it's her sound


# ---------------------------------------------------------------- in a real turn

class SoundSpeaker:
    def __init__(self):
        self.log, self.on_first_audio = [], None

    def say(self, text):
        cb, self.on_first_audio = self.on_first_audio, None
        if cb:
            cb()                                         # like the playback thread does
        self.log.append(("say", text))

    def wait(self):
        pass

    def chime(self, kind):
        self.log.append(("chime", kind))

    def thinking(self, on, volume=0.05):
        self.log.append(("thinking", on))


def _stella(brain, voice=True, **wake):
    cfg = {"assistant": {"name": "Stella"}, "debug": {"show_timings": False}, "tts": {},
           "wake": {"sounds": True, **wake}}
    st = core.Stella(cfg, brain, SoundSpeaker())
    st.ui_sounds = voice
    st._thinking = _cue([])
    st._thinking._start = lambda: st.speaker.thinking(True)
    st._thinking._stop = lambda: st.speaker.thinking(False)
    return st


class SlowBrain:
    """Takes long enough that the thinking timer goes off before the first word."""
    last_stats, history = {}, []

    def stream_reply(self, text, nudge=""):
        FakeTimer.made[-1].fire()
        yield "Okay, here you go."


class QuickBrain:
    last_stats, history = {}, []

    def stream_reply(self, text, nudge=""):
        yield "Okay, here you go."


def test_slow_reply_gets_the_thinking_sound_until_she_talks():
    import time
    st = _stella(SlowBrain())
    st.respond("what's the weather", time.perf_counter())
    log = st.speaker.log
    assert log[:2] == [("thinking", True), ("thinking", False)]
    assert log[2][0] == "say"                            # stopped before her first sentence played
    assert FakeTimer.made[-1].wait <= 0.8


def test_quick_reply_never_hears_it():
    import time
    st = _stella(QuickBrain())
    st.respond("hi", time.perf_counter())
    assert ("thinking", True) not in st.speaker.log


def test_text_mode_and_settings_turn_it_off():
    import time
    for st in (_stella(SlowBrain(), voice=False), _stella(SlowBrain(), thinking_sound=False),
               _stella(SlowBrain(), sounds=False)):
        FakeTimer.made = [FakeTimer(0, lambda: None)]    # a stand-in, in case nothing gets armed
        st.respond("hi", time.perf_counter())
        assert ("thinking", True) not in st.speaker.log


def test_brain_error_stops_it_and_blips():
    import time

    class Broken:
        last_stats, history = {}, []

        def stream_reply(self, text, nudge=""):
            FakeTimer.made[-1].fire()
            raise ConnectionError("no Ollama")
            yield

    st = _stella(Broken())
    st.respond("hi", time.perf_counter())
    assert st.speaker.log == [("thinking", True), ("thinking", False), ("chime", "miss")]


def test_timer_announcement_starts_with_a_ding():
    st = _stella(QuickBrain())
    st.announce("Your pizza timer is done.")
    assert st.speaker.log == [("chime", "ding"), ("say", "Your pizza timer is done.")]
