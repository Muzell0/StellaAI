"""The hands-free main loop, end to end, with a fake mic, fake Whisper, fake brain, fake voice."""

import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main  # noqa: E402
import stella.listener as listener_mod  # noqa: E402
import stella.vad as vad_mod  # noqa: E402


class FakeSpeaker:
    def __init__(self):
        self.said, self.chimes = [], []
        self.on_first_audio = None

    def say(self, text):
        self.said.append(text)

    def wait(self):
        pass

    def chime(self, kind):
        self.chimes.append(kind)


class FakeBrain:
    def __init__(self):
        self.heard = []
        self.last_stats = {}

    def stream_reply(self, text):
        self.heard.append(text)
        yield "Sure thing."


class FakeSTT:
    """Returns scripted transcripts; the 'audio' payload is just the transcript string."""
    def transcribe(self, audio):
        return audio


class FakeListener:
    instance = None

    def __init__(self, events, vad, detector, **kw):
        self.events = events
        self.calls = []
        FakeListener.instance = self

    def start(self):
        pass

    def stop(self):
        self.calls.append(("stop",))

    def idle(self):
        self.calls.append(("idle",))

    def capture(self, timeout):
        self.calls.append(("capture", timeout))

    def pause(self):
        self.calls.append(("pause",))


class BlockingStdin:
    def __iter__(self):
        threading.Event().wait()  # never returns, like a terminal nobody types into
        return iter(())


def test_full_hands_free_conversation(monkeypatch):
    monkeypatch.setattr(listener_mod, "Listener", FakeListener)
    monkeypatch.setattr(vad_mod, "load_vad", lambda: vad_mod.EnergyVAD())
    monkeypatch.setattr(sys, "stdin", BlockingStdin())

    cfg = {
        "assistant": {"name": "Stella"},
        "debug": {"show_timings": False},
        "tts": {"fast_start": True},
        "audio": {"silence_seconds": 0.6},
        "wake": {"mode": "name", "follow_up_seconds": 6, "sounds": True},
        "vad": {"threshold": 0.5},
    }
    speaker, brain = FakeSpeaker(), FakeBrain()
    st = main.Stella(cfg, brain, speaker)

    t = threading.Thread(target=main.run_hands_free, args=(st, FakeSTT(), None), daemon=True)
    t.start()
    while FakeListener.instance is None:
        pass
    lis = FakeListener.instance
    ev = lis.events

    ev.put(("segment", "Hey Stella, what time is it?"))   # one breath
    ev.put(("timeout", None))                              # no follow-up: back to sleep
    ev.put(("segment", "pass me the chips"))               # not for her
    ev.put(("segment", "Stella."))                         # name only: chime and listen
    ev.put(("command", "tell me a joke"))
    ev.put(("command", "Stella?"))                         # just her name in a follow-up: listen, don't answer
    ev.put(("command", "Hey Stella, another one"))         # name again during follow-up gets stripped
    ev.put(("typed", "typed works too"))
    ev.put(("announce", "Your pizza timer is done."))      # a timer finishing between turns
    ev.put(("command", "goodbye Stella"))
    t.join(timeout=5)
    assert not t.is_alive()

    assert brain.heard == ["what time is it?", "tell me a joke", "another one", "typed works too"]
    assert " ".join(speaker.said[-len(st.last_sign_off.split(". ")):]) == st.last_sign_off
    assert "Your pizza timer is done." in speaker.said
    assert speaker.chimes == ["sleep", "wake", "wake", "wake"]
    assert "Stella?" not in brain.heard
    assert ("capture", 6.0) in lis.calls      # follow-up window after answering
    assert ("capture", 5.0) in lis.calls      # listening after "Stella."
    assert lis.calls[-1] == ("stop",)
    # "pass me the chips" just sends her back to waiting
    assert lis.calls.count(("idle",)) >= 3


def test_repeated_line_is_not_spoken_again():
    import main
    leg = "You're gonna be busy, so don't let me catch you skipping leg day or anything."

    class Brain:
        history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": f"January. {leg}"}]
        last_tool_calls = []

        def stream_reply(self, text):
            yield "Go to class. "
            yield leg

    class Spk:
        on_first_audio = None
        said = []
        def say(self, t): self.said.append(t)
        def wait(self): pass

    spk = Spk()
    st = main.Stella({"assistant": {"name": "Stella"}, "debug": {}, "tts": {}}, Brain(), spk)
    st.respond("when do classes start", 0.0)
    assert spk.said == ["Go to class."]


def _stella_with(reply_parts, history, tools_used=()):
    import main

    class Brain:
        def __init__(self):
            self.history = history
            self.last_tool_calls = []

        def stream_reply(self, text):
            self.last_tool_calls = list(tools_used)
            yield from reply_parts

    class Spk:
        on_first_audio = None
        def __init__(self): self.said = []
        def say(self, t): self.said.append(t)
        def wait(self): pass

    spk = Spk()
    st = main.Stella({"assistant": {"name": "Stella"}, "debug": {}, "tts": {}}, Brain(), spk)
    return st, spk


def test_repeated_tool_confirmation_is_still_said():
    hist = [{"role": "user", "content": "open spotify"}, {"role": "assistant", "content": "Opening Spotify for you now."}]
    st, spk = _stella_with(["Opening Spotify for you now."], hist, tools_used=[("open_app", {}, "Opened Spotify.")])
    st.respond("open spotify again", 0.0)
    assert spk.said == ["Opening Spotify for you now."]


def test_she_never_goes_silent_from_the_repeat_filter():
    line = "Honestly that plan is still pretty solid to me."
    st, spk = _stella_with([line], [{"role": "user", "content": "x"}, {"role": "assistant", "content": line}])
    st.respond("what do you think", 0.0)
    assert spk.said == [line]


def test_bundled_chunk_keeps_new_sentences_around_a_repeat():
    leg = "You're gonna be busy, so don't let me catch you skipping leg day or anything."
    st, spk = _stella_with(["January. " + leg + " Also, the first week is mostly paperwork."],
                           [{"role": "user", "content": "x"}, {"role": "assistant", "content": leg}])
    st.speaker.bundle_chars = 200            # Chatterbox-style: the whole reply arrives as one chunk
    st.respond("when do classes start", 0.0)
    assert spk.said == ["January.", "Also, the first week is mostly paperwork."]   # repeat gone, neighbor kept


def test_empty_reply_is_flagged_not_silent(capsys):
    st, spk = _stella_with([], [])
    events = []
    st.bus = type("B", (), {"emit": lambda self, kind, **d: events.append(kind)})()
    st.respond("hello?", 0.0)
    assert "empty reply" in capsys.readouterr().out and "error" in events
