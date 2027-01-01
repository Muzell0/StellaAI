"""Clap wake (stella/clap.py): double clap wakes her, nothing else does. Synthetic audio only, no mic.

A synthetic clap is a burst of hiss that dies away in a few ms, with a little room reverb. The
things that must NOT wake her: one clap, three claps, talking (with sharp "t" and "k" sounds in it),
steady noise, a drum loop (with a clap sample on the snare), and claps while she's talking.
"""

import queue
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.clap import (ClapDetector, ClapThresholds, clap_features, clap_settings, make_clap,  # noqa: E402
                         parse_sensitivity)
from stella.echo import PassThrough  # noqa: E402
from stella.listener import CAPTURE, IDLE, SPEAKING, WAITING, Listener  # noqa: E402
from stella.vad import FRAME, EnergyVAD  # noqa: E402

R = 16000


# ---------------------------------------------------------------- synthetic sounds

def rng(seed=0):
    return np.random.default_rng(seed)


def room(secs, level=0.002, seed=0):
    """A quiet room: faint hiss."""
    return (rng(seed).standard_normal(int(secs * R)) * level).astype(np.float32)


def clap(amp=0.5, seed=1, tau=0.006, reverb=0.1):
    r = rng(seed)
    t = np.arange(int(0.15 * R)) / R
    x = r.standard_normal(len(t)) * np.exp(-t / tau)
    x = np.diff(np.concatenate([[0.0], x])) * 0.7 + x * 0.3          # tilt it up, like a real clap
    x = x + r.standard_normal(len(t)) * np.exp(-t / 0.08) * reverb    # a bit of room
    return (x / np.abs(x).max() * amp).astype(np.float32)


def put(base, sound, at):
    i = int(at * R)
    base[i:i + len(sound)] += sound[: len(base) - i]
    return base


def claps(times, secs=3.5, amp=0.5, seed=0):
    audio = room(secs, seed=seed)
    for k, at in enumerate(times):
        put(audio, clap(amp, seed=seed * 100 + k + 1), at)
    return audio


def voice(secs, amp=0.3, seed=3):
    """Talking: a buzzy voice (harmonics of a wobbling pitch) in syllables, four a second, each
    starting with a sharp "t"/"k" burst, which is the clap-like part."""
    t = np.arange(int(secs * R)) / R
    f0 = 130 + 25 * np.sin(2 * np.pi * 2.5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / R
    x = sum(np.sin(k * phase) / k for k in range(1, 16))
    x = x * np.clip(np.sin(2 * np.pi * 4 * t), 0, 1) ** 0.5
    x = (x / np.abs(x).max() * amp).astype(np.float32)
    for k in range(int(secs * 4)):
        put(x, clap(amp * 1.2, seed=seed * 50 + k, tau=0.008, reverb=0.0), k * 0.25)
    return x


def drum_loop(secs, bpm, amp=0.5, chords=True, seed=5):
    """Music: kick on every beat, a clap sample on 2 and 4, hi-hats in between, chords underneath."""
    out = room(secs, seed=seed)
    per = 60.0 / bpm
    tt = np.arange(int(0.2 * R)) / R
    kick = (np.sin(2 * np.pi * (60 + 100 * np.exp(-tt / 0.02)) * tt) * np.exp(-tt / 0.08)).astype(np.float32)
    t, i = 0.3, 0
    while t < secs - 0.3:
        put(out, kick * amp, t)
        if i % 2 == 1:
            put(out, clap(amp * 0.8, seed=seed + i, tau=0.01), t)
        put(out, clap(amp * 0.2, seed=seed + 1000 + i, tau=0.003, reverb=0.0), t + per / 2)
        t, i = t + per, i + 1
    if chords:
        tt = np.arange(len(out)) / R
        out += (0.15 * amp * sum(np.sin(2 * np.pi * f * tt) for f in (220, 277, 330))).astype(np.float32)
    return out


def run(audio, detector=None, armed=lambda t: True, **kw):
    """Feed audio in 32 ms frames, like the listener does. Returns the times she woke."""
    d = detector or ClapDetector(**kw)
    wakes = []
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        t = i / R
        if d.feed(audio[i:i + FRAME], armed=armed(t)):
            wakes.append(round(t, 2))
    return wakes


# ---------------------------------------------------------------- what counts as a clap

def test_features_tell_a_clap_from_a_voice():
    buf = np.concatenate([room(0.1), clap(), room(0.2)])
    c = clap_features(buf, 1600 + int(np.argmax(np.abs(clap()[:300]))))
    v = clap_features(np.concatenate([room(0.1), voice(0.5), room(0.2)]), 1600 + 1000)
    assert c["crest"] > 3 and v["crest"] < 2
    assert c["high_band"] > 0.8 and v["high_band"] < 0.2
    assert c["flatness"] > 0.4
    assert c["decay_db"] > 15 and v["decay_db"] < 15


# ---------------------------------------------------------------- the pattern

def test_double_clap_wakes_once_just_after_the_second_clap():
    wakes = run(claps([1.0, 1.35]))
    assert len(wakes) == 1
    assert 1.35 < wakes[0] < 2.1            # a short quiet beat to be sure no third clap is coming


@pytest.mark.parametrize("gap", [0.2, 0.35, 0.5, 0.75])
def test_double_clap_anywhere_in_the_gap_window(gap):
    assert len(run(claps([1.0, 1.0 + gap]))) == 1


def test_single_clap_does_not_wake():
    assert run(claps([1.0])) == []


@pytest.mark.parametrize("n", [3, 4, 6])
def test_three_or_more_claps_do_not_wake(n):
    assert run(claps([1.0 + 0.35 * k for k in range(n)], secs=1.0 + 0.35 * n + 2)) == []


def test_claps_too_close_or_too_far_apart_do_not_wake():
    assert run(claps([1.0, 1.11])) == []           # a flam, not two claps
    assert run(claps([1.0, 2.0])) == []            # two separate single claps


def test_gap_window_is_configurable():
    audio = claps([1.0, 2.0])
    assert run(audio) == []
    assert len(run(audio, gap=(0.5, 1.2))) == 1


def test_claps_right_after_another_sound_do_not_wake():
    audio = claps([1.5, 1.85])
    put(audio, voice(0.3, seed=9), 1.0)          # talking right up to 1.3 s
    assert run(audio) == []


# ---------------------------------------------------------------- things that are not claps

@pytest.mark.parametrize("sens", ["medium", "high", 1.0])
def test_talking_does_not_wake(sens):
    audio = room(6)
    put(audio, voice(4.0), 1.0)
    assert run(audio, sensitivity=sens) == []


@pytest.mark.parametrize("level", [0.002, 0.02, 0.1])
def test_steady_noise_does_not_wake(level):
    assert run(room(4, level=level), sensitivity="high") == []


@pytest.mark.parametrize("bpm", [70, 90, 120, 140])
@pytest.mark.parametrize("amp", [0.1, 0.3, 0.6])
def test_music_beat_does_not_wake(bpm, amp):
    assert run(drum_loop(8, bpm, amp, chords=False), sensitivity="high") == []
    assert run(drum_loop(8, bpm, amp, chords=True), sensitivity="high") == []


def test_a_clap_sample_looping_does_not_wake():
    for gap in (0.3, 0.5, 0.7):
        times = [0.8 + gap * k for k in range(int(5 / gap))]
        assert run(claps(times, secs=7)) == [], gap


def test_real_double_clap_over_loud_music_is_ignored():
    audio = drum_loop(5, 120, 0.6)
    put(audio, clap(0.9, seed=41), 2.0)
    put(audio, clap(0.9, seed=42), 2.4)
    assert run(audio, sensitivity="high") == []      # better to miss than to wake on a song


# ---------------------------------------------------------------- arming, cooldown, sensitivity

def test_not_armed_means_no_wake():
    audio = claps([1.0, 1.35])
    assert run(audio, armed=lambda t: False) == []
    assert run(audio, armed=lambda t: not 0.8 < t < 2.2) == []   # she was talking over the claps
    assert run(audio, armed=lambda t: t > 1.1) == []             # armed halfway through the pattern


def test_cooldown_after_a_wake():
    audio = claps([1.0, 1.35, 3.0, 3.35], secs=5)
    assert len(run(audio, cooldown=2.5)) == 1
    assert len(run(audio, cooldown=0.5)) == 2
    later = claps([1.0, 1.35, 4.5, 4.85], secs=6)
    assert len(run(later, cooldown=2.5)) == 2


def test_cooldown_survives_reset():
    d = ClapDetector(cooldown=5.0)
    assert len(run(claps([1.0, 1.35]), detector=d)) == 1
    d.reset()
    assert run(claps([1.0, 1.35], seed=4), detector=d) == []


def test_sensitivity_moves_every_threshold():
    low, med, high = (ClapThresholds(parse_sensitivity(s)) for s in ("low", "medium", "high"))
    for name in ("over_db", "rise_db", "min_peak", "crest", "high_band", "flatness", "decay_db"):
        assert getattr(low, name) > getattr(med, name) > getattr(high, name), name


def test_sensitivity_changes_what_wakes_her():
    soft = claps([1.0, 1.4], amp=0.08)
    assert run(soft, sensitivity="low") == []
    assert run(soft, sensitivity="medium") == []
    assert len(run(soft, sensitivity="high")) == 1
    loud = claps([1.0, 1.4], amp=0.5)
    assert all(len(run(loud, sensitivity=s)) == 1 for s in ("low", "medium", "high"))


def test_parse_sensitivity():
    assert parse_sensitivity("low") == 0.25 and parse_sensitivity("High") == 0.75
    assert parse_sensitivity("medium") == parse_sensitivity(None) == parse_sensitivity("loud?") == 0.5
    assert parse_sensitivity(0.3) == 0.3 and parse_sensitivity("0.9") == 0.9
    assert parse_sensitivity(5) == 1.0 and parse_sensitivity(-1) == 0.0


def test_notes_explain_what_it_heard():
    d = ClapDetector()
    run(claps([1.0, 1.35, 1.7]), detector=d)
    notes = list(d.notes)
    assert sum(n.startswith("clap (") for n in notes) == 3
    assert "three or more claps: not a wake" in notes


# ---------------------------------------------------------------- config

def test_clap_settings_off_by_default():
    assert clap_settings({}) is None and make_clap({"clap": False}) is None
    s = clap_settings({"clap": True})
    assert s["sensitivity"] == 0.5 and s["gap"] == (0.15, 0.8) and s["cooldown"] == 2.0
    s = clap_settings({"clap": "on", "clap_sensitivity": "high", "clap_gap_seconds": [0.2, 1.0],
                       "clap_cooldown_seconds": 3})
    assert s["sensitivity"] == 0.75 and s["gap"] == (0.2, 1.0) and s["cooldown"] == 3.0
    assert clap_settings({"clap": True, "clap_gap_seconds": "soon"})["gap"] == (0.15, 0.8)
    assert isinstance(make_clap({"clap": True}), ClapDetector)


def test_the_real_config_has_clap_off():
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parent.parent / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["wake"]["clap"] is False
    assert clap_settings(cfg["wake"]) is None


# ---------------------------------------------------------------- inside the listener

def _listener(wake=None):
    q = queue.Queue()
    lis = Listener(q, EnergyVAD(0.01), wake, clap=ClapDetector())
    lis.echo = PassThrough()
    return lis, q


def _feed(lis, audio):
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        lis.process(audio[i:i + FRAME])


def _events(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


def test_listener_double_clap_wakes_like_the_wake_word():
    lis, q = _listener()
    lis.idle()
    _feed(lis, claps([1.0, 1.35], secs=2.3))
    ev = _events(q)
    assert ("clap", 2) in ev
    assert lis.state == CAPTURE and lis.seg.timeout == 5.0


def test_listener_ignores_claps_while_she_talks():
    lis, q = _listener()
    lis.speaking()
    _feed(lis, claps([1.0, 1.35]))
    assert not any(k == "clap" for k, _ in _events(q)) and lis.state == SPEAKING
    lis.pause()                                  # busy thinking
    _feed(lis, claps([1.0, 1.35], seed=2))
    assert not any(k == "clap" for k, _ in _events(q)) and lis.state == WAITING


def test_listener_ignores_claps_while_her_speaker_is_playing():
    lis, q = _listener()
    lis.idle()
    lis.echo.meter.ref.extend([0.05] * 100)      # she's making sound (a chime, the end of a reply)
    audio = claps([1.0, 1.35])
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        lis.echo.meter.ref.extend([0.05] * 3)    # ...the whole time
        lis.process(audio[i:i + FRAME])
    assert not any(k == "clap" for k, _ in _events(q)) and lis.state == IDLE


def test_listener_clap_notes_only_when_asked():
    lis, q = _listener()
    lis.idle()
    _feed(lis, claps([1.0]))
    assert not any(k == "clap_note" for k, _ in _events(q))
    lis.clap_debug = True
    _feed(lis, claps([1.0], seed=3))
    notes = [p for k, p in _events(q) if k == "clap_note"]
    assert any(n.startswith("clap (") for n in notes) and any("one clap" in n for n in notes)


def test_listener_without_clap_is_unchanged():
    q = queue.Queue()
    lis = Listener(q, EnergyVAD(0.01), None)
    assert lis.clap is None
    lis.idle()
    _feed(lis, claps([1.0, 1.35]))
    assert not any(k == "clap" for k, _ in _events(q))


# ---------------------------------------------------------------- the hands-free loop

def test_hands_free_loop_handles_a_clap(monkeypatch, capsys):
    import stella.listener as listener_mod
    import stella.vad as vad_mod
    from stella import core, modes
    from tests.test_main_loop import BlockingStdin, FakeBrain, FakeListener, FakeSpeaker, FakeSTT

    made = {}

    class ClapListener(FakeListener):
        def __init__(self, events, vad, detector, **kw):
            super().__init__(events, vad, detector, **kw)
            made.update(kw)

    monkeypatch.setattr(listener_mod, "Listener", ClapListener)
    monkeypatch.setattr(vad_mod, "load_vad", lambda: vad_mod.EnergyVAD())
    monkeypatch.setattr(sys, "stdin", BlockingStdin())
    FakeListener.instance = None
    cfg = {"assistant": {"name": "Stella"}, "debug": {"show_timings": False}, "tts": {},
           "audio": {"silence_seconds": 0.6}, "vad": {"threshold": 0.5},
           "wake": {"mode": "name", "follow_up_seconds": 6, "sounds": True, "barge_in": "off",
                    "clap": True, "clap_sensitivity": "high", "show_claps": True}}
    speaker, brain = FakeSpeaker(), FakeBrain()
    st = core.Stella(cfg, brain, speaker)
    t = threading.Thread(target=modes.run_hands_free, args=(st, FakeSTT(), None), daemon=True)
    t.start()
    while FakeListener.instance is None:
        pass
    lis = FakeListener.instance
    lis.events.put(("clap_note", "clap (crest 3.9)"))
    lis.events.put(("clap", 2))
    lis.events.put(("command", "what time is it"))
    lis.events.put(("typed", "goodbye"))
    t.join(timeout=5)
    assert not t.is_alive()

    assert isinstance(made["clap"], ClapDetector) and made["clap"].th.sensitivity == 0.75
    assert lis.clap_debug is True
    assert brain.heard == ["what time is it"]
    assert speaker.chimes[:1] == ["wake"]
    out = capsys.readouterr().out
    assert "[boot] clap wake: on" in out and "sensitivity high" in out
    assert "or clap twice" in out and "(double clap) listening..." in out and "(clap check: clap (crest 3.9))" in out


def test_hands_free_loop_clap_off_by_default(monkeypatch, capsys):
    import stella.listener as listener_mod
    import stella.vad as vad_mod
    from stella import core, modes
    from tests.test_main_loop import BlockingStdin, FakeBrain, FakeListener, FakeSpeaker, FakeSTT

    made = {}

    class ClapListener(FakeListener):
        def __init__(self, events, vad, detector, **kw):
            super().__init__(events, vad, detector, **kw)
            made.update(kw)

    monkeypatch.setattr(listener_mod, "Listener", ClapListener)
    monkeypatch.setattr(vad_mod, "load_vad", lambda: vad_mod.EnergyVAD())
    monkeypatch.setattr(sys, "stdin", BlockingStdin())
    FakeListener.instance = None
    cfg = {"assistant": {"name": "Stella"}, "debug": {"show_timings": False}, "tts": {},
           "audio": {"silence_seconds": 0.6}, "vad": {"threshold": 0.5},
           "wake": {"mode": "name", "follow_up_seconds": 6, "sounds": True, "barge_in": "off"}}
    st = core.Stella(cfg, FakeBrain(), FakeSpeaker())
    t = threading.Thread(target=modes.run_hands_free, args=(st, FakeSTT(), None), daemon=True)
    t.start()
    while FakeListener.instance is None:
        pass
    FakeListener.instance.events.put(("typed", "goodbye"))
    t.join(timeout=5)
    assert not t.is_alive()
    assert made["clap"] is None
    assert "clap" not in capsys.readouterr().out.lower()
