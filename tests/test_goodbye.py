"""Saying goodbye after a long chat: she offers to save it to the vault first (stella/goodbye.py).
Fake brain, fake voice, fake mic: no GPU, Ollama or network."""

import os
import queue
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella import core, modes  # noqa: E402
from stella.goodbye import Farewell, parse_note, when_word  # noqa: E402
from stella.memory import ConversationLog, Memory, VaultWriter  # noqa: E402
from stella.tools import ToolBox  # noqa: E402
import stella.listener as listener_mod  # noqa: E402
import stella.vad as vad_mod  # noqa: E402

NOTE = "Title: NAS build plan\n\n## Decisions\n- Two 8TB drives \u2014 mirrored\n- Case: Jonsbo N3"


class FakeBrain:
    user_name = "Sam"

    def __init__(self, note=NOTE, fail=False):
        self.note, self.fail = note, fail
        self.jobs = []
        self.heard = []
        self.last_stats = {}

    def complete(self, system, text, max_tokens=None):
        self.jobs.append((system, text))
        if self.fail:
            raise RuntimeError("Ollama isn't running")
        return self.note

    def stream_reply(self, text, nudge=""):
        self.heard.append(text)
        yield "Sure thing."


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


class LineSt:
    """Just enough of Stella for Farewell.run: remembers what she said."""
    name = "Stella"

    def __init__(self):
        self.lines = []

    def say_line(self, line, state="speaking"):
        self.lines.append(line)


def chat(log, n, minutes_ago=3):
    """n exchanges a minute apart, the last one `minutes_ago` minutes ago."""
    now = time.time()
    for i in range(n):
        log.add(f"NAS question {i}", f"NAS answer {i}", when=now - (minutes_ago + n - 1 - i) * 60)


@pytest.fixture
def setup(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    log = ConversationLog(tmp_path / "conv", user="Sam")
    mem = Memory(log, VaultWriter(vault), "ask")
    return mem, vault


def notes_in(vault):
    folder = vault / "Stella"
    return [p for p in folder.glob("*.md") if p.stem != "Stella"] if folder.exists() else []


def answers(*replies):
    """An ask() that gives these answers in order and records the seconds it was given."""
    asked = []

    def ask(seconds):
        asked.append(seconds)
        return replies[len(asked) - 1]
    ask.asked = asked
    return ask


# ---------------------------------------------------------------------------- when she offers

def test_offers_after_a_long_sitting(setup):
    mem, _ = setup
    chat(mem.log, 6)
    assert Farewell(mem, FakeBrain(), turns=6).should_offer()


def test_not_after_a_short_chat(setup):
    mem, _ = setup
    chat(mem.log, 5)
    assert not Farewell(mem, FakeBrain(), turns=6).should_offer()


def test_only_this_sitting_counts(setup):
    mem, _ = setup
    now = time.time()
    for i in range(10):                                   # this morning: long, but hours ago
        mem.log.add(f"morning {i}", "ok", when=now - 10 * 3600 + i * 60)
    chat(mem.log, 2)
    assert len(mem.log.session(mem.session_gap_hours)) == 2
    assert not Farewell(mem, FakeBrain(), turns=6).should_offer()


def test_zero_turns_turns_it_off(setup):
    mem, _ = setup
    chat(mem.log, 20)
    assert not Farewell(mem, FakeBrain(), turns=0).should_offer()


def test_not_when_vault_saves_are_off(setup, tmp_path):
    mem, vault = setup
    chat(mem.log, 8)
    assert not Farewell(Memory(mem.log, VaultWriter(vault), "off"), FakeBrain()).should_offer()
    assert not Farewell(Memory(mem.log, None, "ask"), FakeBrain()).should_offer()   # no vault to write to
    assert not Farewell(None, FakeBrain()).should_offer()


def test_not_without_the_conversation_log(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    assert not Farewell(Memory(None, VaultWriter(vault), "ask"), FakeBrain()).should_offer()


def test_not_when_something_was_already_saved_this_sitting(setup):
    mem, vault = setup
    chat(mem.log, 8)
    box = ToolBox({}, memory=mem)
    box.ctx.last_user_text = "save that to my vault"
    assert box.run("save_to_vault", {"title": "NAS plan", "content": "- two drives"}).startswith("Saved")
    assert not Farewell(mem, FakeBrain()).should_offer()


def test_a_note_saved_before_a_restart_counts_too(setup):
    mem, vault = setup
    chat(mem.log, 8)
    VaultWriter(vault).save("Saved earlier tonight", "- something")   # an earlier run, same sitting
    fresh = Memory(mem.log, VaultWriter(vault), "ask")
    assert not Farewell(fresh, FakeBrain()).should_offer()


def test_a_save_before_this_sitting_doesnt_count(setup):
    mem, vault = setup
    chat(mem.log, 8)
    old = VaultWriter(vault).save("Last week's plan", "- something")
    hours_ago = time.time() - 5 * 3600
    os.utime(old, (hours_ago, hours_ago))
    mem.note_saved(hours_ago)
    assert Farewell(mem, FakeBrain()).should_offer()


def test_config_keys():
    f = Farewell.from_config({"memory": {"goodbye_offer_turns": 3, "goodbye_answer_seconds": 4}}, None, None)
    assert (f.turns, f.answer_seconds) == (3, 4.0)
    f = Farewell.from_config({}, None, None)
    assert (f.turns, f.answer_seconds) == (6, 10.0)
    assert Farewell.from_config({"memory": {"goodbye_offer_turns": 0}}, None, None).turns == 0


# ---------------------------------------------------------------------------- his answer

def test_judging_his_answer():
    j = Farewell.judge
    for yes in ("yes", "Yeah", "sure, save it", "yes please", "Stella, yes", "go ahead"):
        assert j(yes, "Stella") == "yes", yes
    for no in ("no", "nah", "no thanks", "don't", "hmm what", "maybe tomorrow", "yes no"):
        assert j(no, "Stella") == "no", no
    assert j(None) == "timeout" and j("  ") == "timeout"
    for bye in ("goodbye", "Goodbye Stella", "bye", "shut down"):
        assert j(bye, "Stella") == "exit", bye


def test_note_parsing():
    title, body = parse_note(NOTE)
    assert title == "NAS build plan"
    assert body.startswith("## Decisions") and "\u2014" not in body and "8TB drives, mirrored" in body
    assert parse_note("- 5\u201310 min \u2013 tops")[1] == "- 5-10 min, tops"
    assert parse_note("# Leg day\n- squats")[0] == "Leg day"
    assert parse_note("**Title:** Pizza night\n- pepperoni")[0] == "Pizza night"
    assert parse_note("- just bullets") == ("Chat recap", "- just bullets")
    with pytest.raises(ValueError):
        parse_note("Title: nothing else")
    assert when_word(22) == "tonight" and when_word(2) == "tonight" and when_word(14) == "today"


# ---------------------------------------------------------------------------- the flow

def test_yes_saves_a_summary_note(setup):
    mem, vault = setup
    chat(mem.log, 6)
    brain, st, ask = FakeBrain(), LineSt(), answers("yeah save it")
    assert Farewell(mem, brain, answer_seconds=7).run(st, ask) == "saved"
    assert ask.asked == [7]
    assert "save" in st.lines[0] and st.lines[0].endswith("to your vault?")
    assert st.lines[-1] == "Done, it's in your vault as NAS build plan."
    system, log_text = brain.jobs[0]
    assert "Sam" in system and "NAS question 5" in log_text and "6 exchanges" in log_text
    [note] = notes_in(vault)
    text = note.read_text(encoding="utf-8")
    assert "NAS build plan" in note.stem and "chat-recap" in text and "Jonsbo N3" in text
    assert "\u2014" not in text
    assert not Farewell(mem, brain).should_offer()      # saved: no second offer this sitting


@pytest.mark.parametrize("reply,outcome", [("no", "no"), ("not now", "no"), ("what?", "no"),
                                           (None, "timeout"), ("", "timeout"), ("goodbye Stella", "exit")])
def test_anything_but_yes_just_signs_off(setup, reply, outcome):
    mem, vault = setup
    chat(mem.log, 6)
    brain, st = FakeBrain(), LineSt()
    assert Farewell(mem, brain).run(st, answers(reply)) == outcome
    assert len(st.lines) == 1 and brain.jobs == [] and notes_in(vault) == []


def test_no_offer_means_no_question(setup):
    mem, _ = setup
    chat(mem.log, 2)
    st, ask = LineSt(), answers("yes")
    assert Farewell(mem, FakeBrain()).run(st, ask) == "skipped"
    assert st.lines == [] and ask.asked == []


def test_auto_mode_saves_without_asking(setup):
    mem, vault = setup
    mem.mode = "auto"
    chat(mem.log, 6)
    st, ask = LineSt(), answers()
    assert Farewell(mem, FakeBrain()).run(st, ask) == "saved"
    assert ask.asked == []
    assert "I'm saving" in st.lines[0] and st.lines[-1].startswith("Done")
    assert len(notes_in(vault)) == 1


def test_brain_failure_still_lets_her_shut_down(setup, capsys):
    mem, vault = setup
    chat(mem.log, 6)
    st = LineSt()
    assert Farewell(mem, FakeBrain(fail=True)).run(st, answers("yes")) == "failed"
    assert "couldn't save" in st.lines[-1]
    assert "Ollama isn't running" in capsys.readouterr().out
    assert notes_in(vault) == []


def test_save_failure_still_lets_her_shut_down(setup):
    mem, _ = setup
    chat(mem.log, 6)

    def broken(*a, **k):
        raise OSError("disk full")
    mem.writer.save = broken
    st = LineSt()
    assert Farewell(mem, FakeBrain()).run(st, answers("yes")) == "failed"
    assert "couldn't save" in st.lines[-1]


def test_a_broken_mic_while_asking_just_signs_off(setup):
    mem, _ = setup
    chat(mem.log, 6)

    def ask(seconds):
        raise RuntimeError("mic unplugged")
    st = LineSt()
    assert Farewell(mem, FakeBrain()).run(st, ask) == "failed"
    assert len(st.lines) == 1                # just the question: no "couldn't save", nothing was being saved


def test_ctrl_c_gets_through(setup):
    mem, _ = setup
    chat(mem.log, 6)

    def ask(seconds):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        Farewell(mem, FakeBrain()).run(LineSt(), ask)


# ---------------------------------------------------------------------------- in the real loops

CFG = {
    "assistant": {"name": "Stella"},
    "debug": {"show_timings": False},
    "tts": {"fast_start": True},
    "audio": {"silence_seconds": 0.6},
    "wake": {"mode": "name", "follow_up_seconds": 6, "sounds": True},
    "vad": {"threshold": 0.5},
}


def make_stella(mem, seconds=5.0):
    speaker, brain = FakeSpeaker(), FakeBrain()
    st = core.Stella(CFG, brain, speaker)
    st.farewell = Farewell(mem, brain, answer_seconds=seconds)
    return st, speaker, brain


def spoke_sign_off_last(st, speaker):
    return " ".join(speaker.said[-len(st.last_sign_off.split(". ")):]) == st.last_sign_off


def test_sign_off_asks_first_then_signs_off(setup):
    mem, vault = setup
    chat(mem.log, 6)
    st, speaker, _ = make_stella(mem)
    st.sign_off(answers("yes"))
    assert speaker.said[0].startswith("Before I go")
    assert any(s.startswith("Done") for s in speaker.said)
    assert spoke_sign_off_last(st, speaker)
    assert len(notes_in(vault)) == 1


def test_sign_off_without_a_farewell_is_the_old_goodbye():
    st = core.Stella(CFG, FakeBrain(), FakeSpeaker())
    st.sign_off(answers())
    assert spoke_sign_off_last(st, st.speaker)


class BlockingStdin:
    def __iter__(self):
        threading.Event().wait()  # never returns, like a terminal nobody types into
        return iter(())


def run_text_mode(st, *events):
    q = queue.Queue()
    for e in events:
        q.put(e)
    t = threading.Thread(target=modes.run_text, args=(st, q), daemon=True)
    t.start()
    return t, q


def test_text_mode_typed_yes(setup, monkeypatch):
    monkeypatch.setattr(sys, "stdin", BlockingStdin())
    mem, vault = setup
    chat(mem.log, 6)
    st, speaker, _ = make_stella(mem)
    t, _ = run_text_mode(st, ("typed", "goodbye"), ("web", "yes"))
    t.join(timeout=5)
    assert not t.is_alive()
    assert len(notes_in(vault)) == 1
    assert spoke_sign_off_last(st, speaker)


def test_text_mode_no_answer_times_out(setup, monkeypatch):
    monkeypatch.setattr(sys, "stdin", BlockingStdin())
    mem, vault = setup
    chat(mem.log, 6)
    st, speaker, _ = make_stella(mem, seconds=0.3)
    t0 = time.monotonic()
    t, _ = run_text_mode(st, ("typed", "goodbye"))
    t.join(timeout=5)
    assert not t.is_alive() and time.monotonic() - t0 < 3
    assert notes_in(vault) == []
    assert speaker.said[0].startswith("Before I go") and spoke_sign_off_last(st, speaker)


def test_text_mode_second_goodbye(setup, monkeypatch):
    monkeypatch.setattr(sys, "stdin", BlockingStdin())
    mem, vault = setup
    chat(mem.log, 6)
    st, speaker, brain = make_stella(mem, seconds=30)
    t, _ = run_text_mode(st, ("typed", "goodbye"), ("typed", "goodbye"))
    t.join(timeout=5)
    assert not t.is_alive()
    assert notes_in(vault) == [] and brain.jobs == []
    assert spoke_sign_off_last(st, speaker)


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


class FakeSTT:
    def transcribe(self, audio):
        return audio


def run_hands_free(monkeypatch, st):
    monkeypatch.setattr(listener_mod, "Listener", FakeListener)
    monkeypatch.setattr(vad_mod, "load_vad", lambda: vad_mod.EnergyVAD())
    monkeypatch.setattr(sys, "stdin", BlockingStdin())
    FakeListener.instance = None
    t = threading.Thread(target=modes.run_hands_free, args=(st, FakeSTT(), None), daemon=True)
    t.start()
    deadline = time.monotonic() + 5
    while FakeListener.instance is None and time.monotonic() < deadline:
        time.sleep(0.01)
    return t, FakeListener.instance


def test_hands_free_spoken_yes(setup, monkeypatch):
    mem, vault = setup
    chat(mem.log, 6)
    st, speaker, brain = make_stella(mem, seconds=8)
    t, lis = run_hands_free(monkeypatch, st)
    lis.events.put(("command", "goodbye Stella"))
    lis.events.put(("command", "Stella, yes"))
    t.join(timeout=5)
    assert not t.is_alive()
    assert ("capture", 8) in lis.calls                  # listened for his answer, like a follow-up
    assert len(notes_in(vault)) == 1
    assert brain.heard == []                            # "yes" never went to the brain as a question
    assert spoke_sign_off_last(st, speaker)
    assert lis.calls[-1] == ("stop",)


def test_hands_free_silence(setup, monkeypatch):
    mem, vault = setup
    chat(mem.log, 6)
    st, speaker, _ = make_stella(mem)
    t, lis = run_hands_free(monkeypatch, st)
    lis.events.put(("command", "goodbye Stella"))
    lis.events.put(("timeout", None))                   # he didn't say anything
    t.join(timeout=5)
    assert not t.is_alive()
    assert notes_in(vault) == [] and spoke_sign_off_last(st, speaker)


def test_hands_free_second_goodbye(setup, monkeypatch):
    mem, vault = setup
    chat(mem.log, 6)
    st, speaker, brain = make_stella(mem)
    t, lis = run_hands_free(monkeypatch, st)
    lis.events.put(("command", "goodbye Stella"))
    lis.events.put(("command", "goodbye"))
    t.join(timeout=5)
    assert not t.is_alive()
    assert notes_in(vault) == [] and brain.jobs == []
    assert spoke_sign_off_last(st, speaker)


def test_push_to_talk_answer(monkeypatch):
    import builtins

    class Mic:
        def record_utterance(self):
            return "sure"

    monkeypatch.setattr(builtins, "input", lambda prompt="": "yes")
    assert modes.ptt_answer(Mic(), FakeSTT())(5) == "yes"
    monkeypatch.setattr(builtins, "input", lambda prompt="": "")      # Enter, then talk
    assert modes.ptt_answer(Mic(), FakeSTT())(5) == "sure"

    def never(prompt=""):
        threading.Event().wait(3)
        return ""
    monkeypatch.setattr(builtins, "input", never)
    t0 = time.monotonic()
    assert modes.ptt_answer(Mic(), FakeSTT())(0.3) is None
    assert time.monotonic() - t0 < 2
