"""Barge-in: he talks over her, she stops, keeps only what she actually said, and picks back up if
it was a false alarm."""
import queue

import numpy as np

from stella import core, modes
from stella.echo import EchoMeter, PassThrough
from stella.listener import CAPTURE, SPEAKING, Listener
from stella.player import AudioOut


# ---------------------------------------------------------------- the pieces

def test_audio_out_knows_how_far_she_got_and_cuts_clean():
    out = AudioOut(24000)
    out.play(np.ones(2400, np.float32) * 0.5, tag="First bit.")
    out.play(np.ones(4800, np.float32) * 0.5, tag="Second, longer bit of the reply.")
    out._fill(2400 + 1200)                          # all of chunk 1, a quarter of chunk 2
    tag, frac = out.cut()
    assert out.done_tags == ["First bit."] and tag.startswith("Second") and abs(frac - 0.25) < 0.01
    tail = out._fill(2000)
    assert tail[0] > 0.4 and abs(tail[719]) < 0.01 and not tail[800:].any()   # 30 ms fade, then silence
    assert out.is_idle()


def test_speaker_interrupt_reports_heard_and_unspoken():
    from stella.speak import Speaker
    spk = Speaker.__new__(Speaker)
    spk.muted, spk._gen, spk.sent = False, 0, ["One two three four.", "Five six seven eight.", "Nine ten."]
    spk._text_q, spk._audio_q = queue.Queue(), queue.Queue()
    spk._out = AudioOut(24000)
    for t in spk.sent:
        spk._out.play(np.ones(1000, np.float32) * 0.1, tag=t)
    spk._out._fill(1500)                            # chunk 1 done, halfway through chunk 2
    heard, unspoken = spk.interrupt()
    assert heard == "One two three four. Five six..."
    assert unspoken == ["Five six seven eight.", "Nine ten."]       # resumes from the start of chunk 2
    assert spk.muted
    spk.say("this must not be queued")
    assert spk._text_q.empty()


def test_echo_meter_tells_speakers_from_headphones_and_stays_put():
    rng = np.random.default_rng(0)
    her = (np.abs(np.sin(np.arange(400) / 7.0)) * 0.2 + 0.02).astype(np.float32)   # a talking envelope
    spk, hp = EchoMeter(), EchoMeter()
    for i in range(400):
        frame = rng.standard_normal(160).astype(np.float32) * her[i]
        echo = np.roll(frame, 0) * 0.5 if i < 4 else rng.standard_normal(160).astype(np.float32) * her[i - 4] * 0.5
        spk.push(frame, echo)
        hp.push(frame, rng.standard_normal(160).astype(np.float32) * 0.002)
    assert spk.speakers is True and hp.speakers is False
    for i in range(60):                             # he talks over her for a bit: speakers must not flip
        spk.push(rng.standard_normal(160).astype(np.float32) * 0.1, rng.standard_normal(160).astype(np.float32) * 0.3)
    assert spk.speakers is True


class FakeVAD:
    def __init__(self):
        self.p = 0.0
    def __call__(self, frame):
        return self.p
    def reset(self):
        pass


def _listener(speakers):
    L = Listener(queue.Queue(), FakeVAD(), None)
    L.echo = PassThrough()
    L.echo.available = True
    L.echo.meter._speakers = speakers
    return L


def test_barge_in_starts_the_recording_where_he_started():
    L = _listener(False)                             # headphones
    hits = []
    L.on_barge = hits.append
    L.speaking()
    quiet, loud = np.zeros(512, np.float32), np.ones(512, np.float32) * 0.1
    for _ in range(10):
        L.process(quiet)
    L.seg.vad.p = 0.9
    for i in range(10):
        L.process(loud)
        if hits:
            break
    assert hits == ["voice"] and L.state == CAPTURE
    assert i + 1 == 6                                # headphones: ~0.2 s of him
    assert sum(1 for f in L.seg._seg if f.any()) == 6 and L.seg.speaking   # his first words are in there


def test_no_voice_barge_on_speakers_without_a_canceller():
    L = _listener(True)
    L.echo.available = False
    hits = []
    L.on_barge = hits.append
    L.speaking()
    L.seg.vad.p = 0.99
    for _ in range(40):
        L.process(np.ones(512, np.float32) * 0.1)
    assert not hits and L.state == SPEAKING


def test_false_alarms_make_her_harder_to_interrupt():
    L = _listener(False)
    easy = L.rule()
    L.false_alarm(); L.false_alarm()
    hard = L.rule()
    assert hard.hot > easy.hot and hard.threshold > easy.threshold


def test_own_echo_and_stop_words():
    said = "The universe is expanding, and every galaxy is moving away from every other galaxy."
    assert core.is_own_echo("every galaxy is moving away", said, [])
    assert core.is_own_echo("", said, [])
    assert not core.is_own_echo("wait, tell me more about the galaxy thing", said, [])
    assert not core.is_own_echo("is the universe expanding forever", said, [])   # her words, his question
    assert core.is_stop("Stella, stop.") and core.is_stop("okay okay") and core.is_stop("Hey Stella, never mind")
    assert not core.is_stop("stop the timer")


# ---------------------------------------------------------------- the whole turn

class CutSpeaker:
    """Plays nothing, but behaves like the real one when cut off after `cut_after` chunks."""
    on_first_audio = None
    bundle_chars = 0
    fast_start = False

    def __init__(self, st_ref, cut_after):
        self.sent, self.muted, self.st, self.cut_after = [], False, st_ref, cut_after
    def begin(self):
        self.sent, self.muted = [], False
    def say(self, t):
        if self.muted:
            return
        self.sent.append(t)
        if len(self.sent) == self.cut_after:
            self.st[0].interrupt("voice")     # he talks right as this chunk starts playing
    def interrupt(self):
        self.muted = True
        return (" ".join(self.sent[:-1]) + " " + self.sent[-1].split()[0] + "...").strip(), self.sent[-1:]
    def wait(self):
        pass
    def chime(self, k):
        pass


class Brain:
    def __init__(self):
        self.history, self.last_tool_calls, self.closed = [], [], False
    def stream_reply(self, text, nudge=""):
        try:
            for s in ("Rome was founded in 753 BC. ", "It has the Colosseum and the Pantheon. ",
                      "Naples is two hours south. ", "Go for the pizza. "):
                yield s
            self.remember(text, "full reply")       # only if it ran to the end
        except GeneratorExit:
            self.closed = True
            raise
    def remember(self, user, reply):
        if reply:
            self.history += [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]


def _stella(cut_after):
    ref = [None]
    b = Brain()
    spk = CutSpeaker(ref, cut_after)
    st = core.Stella({"assistant": {"name": "Stella"}, "debug": {}, "tts": {}}, b, spk)
    ref[0] = st
    return st, b, spk


def test_cut_off_reply_remembers_only_what_she_said():
    st, b, spk = _stella(cut_after=2)
    st.respond("Tell me about Rome", 0.0)
    info = st.cut_info
    assert info is not None and info["heard"] == "Rome was founded in 753 BC. It..."
    assert b.history == [{"role": "user", "content": "Tell me about Rome"},
                         {"role": "assistant", "content": "Rome was founded in 753 BC. It..."}]
    assert "Naples" in " ".join(info["unspoken"])     # the rest is kept, in case it was a false alarm


def test_false_alarm_picks_back_up_and_remembers_everything():
    st, b, spk = _stella(cut_after=2)
    st.respond("Tell me about Rome", 0.0)
    info, st.cut_info = st.cut_info, None
    spk.cut_after = 0
    st.resume(info)
    assert spk.sent[0].startswith("It has the Colosseum")             # from the start of the cut sentence
    assert "Go for the pizza" in " ".join(spk.sent)
    assert b.history[-1]["content"].startswith("Rome was founded") and "pizza" in b.history[-1]["content"]
    assert len(b.history) == 2


def test_interrupt_does_nothing_when_she_is_not_talking():
    st, b, spk = _stella(cut_after=99)
    st.interrupt("voice")
    assert st.cut_info is None


# ---------------------------------------------------------------- the hands-free loop, end to end

def test_hands_free_barge_in_conversation(monkeypatch):
    import sys
    import threading
    import stella.echo as echo_mod
    import stella.listener as listener_mod
    import stella.vad as vad_mod
    from tests.test_main_loop import BlockingStdin, FakeListener, FakeSTT

    class BargeListener(FakeListener):
        def speaking(self):
            self.calls.append(("speaking",))
        def false_alarm(self):
            self.calls.append(("false_alarm",))

    class Spk(CutSpeaker):
        def __init__(self):
            super().__init__(None, 0)
            self.spoken, self.chimes = [], []
        def say(self, t):
            if self.muted:
                return
            self.sent.append(t)
            self.spoken.append(t)
            if self.cut_after and len(self.sent) == self.cut_after:
                FakeListener.instance.on_barge("voice")      # he talks right as this chunk starts
        def set_tap(self, fn):
            return True
        output_latency = 0.0
        def chime(self, k):
            self.chimes.append(k)

    class B(Brain):
        heard = []
        last_stats = {}
        def stream_reply(self, text, nudge=""):
            B.heard.append(text)
            if "Naples" in text:
                for w in ("Naples is loud, chaotic, and perfect. ", "The pizza there ruins every other pizza. "):
                    yield w
                return
            yield from Brain.stream_reply(self, text, nudge)

    monkeypatch.setattr(listener_mod, "Listener", BargeListener)
    monkeypatch.setattr(vad_mod, "load_vad", lambda: vad_mod.EnergyVAD())
    monkeypatch.setattr(echo_mod, "make_echo", lambda *a, **k: echo_mod.PassThrough())
    monkeypatch.setattr(sys, "stdin", BlockingStdin())
    FakeListener.instance = None
    cfg = {"assistant": {"name": "Stella"}, "debug": {"show_timings": False}, "tts": {},
           "audio": {"silence_seconds": 0.6}, "vad": {"threshold": 0.5},
           "wake": {"mode": "name", "follow_up_seconds": 6, "sounds": True}}
    spk, brain = Spk(), B()
    st = core.Stella(cfg, brain, spk)
    t = threading.Thread(target=modes.run_hands_free, args=(st, FakeSTT(), None), daemon=True)
    t.start()
    while FakeListener.instance is None or not hasattr(FakeListener.instance, "on_barge"):
        pass
    lis = FakeListener.instance
    done = threading.Event()

    def script():
        import time
        ev = lis.events
        spk.cut_after = 2
        ev.put(("command", "Tell me about Rome"))        # she gets cut off on sentence 2...
        while st.cut_info is None:
            time.sleep(0.01)
        spk.cut_after = 0
        ev.put(("command", "It has the Colosseum and"))  # ...but it was her own voice: pick back up
        while not any("pizza" in s for s in spk.spoken):
            time.sleep(0.01)
        time.sleep(0.05)
        spk.cut_after = 1
        ev.put(("command", "What about Naples"))         # cut off for real this time
        while st.cut_info is None:
            time.sleep(0.01)
        ev.put(("command", "Stella, stop."))             # and he just wanted her to stop
        time.sleep(0.1)
        spk.cut_after = 0
        ev.put(("command", "goodbye Stella"))
        done.set()

    threading.Thread(target=script, daemon=True).start()
    t.join(timeout=10)
    assert done.is_set() and not t.is_alive()
    assert B.heard == ["Tell me about Rome", "What about Naples"]          # "stop" never reached the brain
    assert ("false_alarm",) in lis.calls
    assert ("speaking",) in lis.calls
    rome = [m["content"] for m in brain.history if m["role"] == "assistant"]
    assert "pizza" in rome[0]                     # false alarm: she finished, and remembers all of it
    assert rome[1] == "Naples..."                 # real cut: only what she got out (cut at the first word)
