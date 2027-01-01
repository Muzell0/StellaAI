"""The tray icon (stella/tray.py) and what its buttons do in the main loop. pystray and Pillow aren't
installed in CI, so the icon itself is a fake backend that records what it's shown and lets a test
click its menu."""

import queue
import re
import sys
import threading
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella import core, modes, tray  # noqa: E402
from stella.web import Bus  # noqa: E402
import stella.listener as listener_mod  # noqa: E402
import stella.vad as vad_mod  # noqa: E402


class FakeBackend:
    def __init__(self):
        self.started = None
        self.titles = []
        self.refreshes = 0
        self.stopped = False

    def start(self, name, title, items):
        self.started = (name, title)
        self.titles.append(title)
        self.items = items

    def set_title(self, title):
        self.titles.append(title)

    def refresh(self):
        self.refreshes += 1

    def stop(self):
        self.stopped = True

    # ---- what a person would see and click
    def shown(self):
        return [i for i in self.items if i is not tray.SEPARATOR and (i.visible is None or i.visible())]

    def item(self, text):
        return next(i for i in self.shown() if i.text() == text)

    def click(self, text):
        it = self.item(text)
        assert it.enabled is None or it.enabled(), f"{text} is greyed out"
        it.action()


class FakeConsole:
    available = True

    def __init__(self, shown=True):
        self.shown, self.calls = shown, []

    def visible(self):
        return self.shown

    def show(self):
        self.calls.append("show")
        self.shown = True

    def hide(self):
        self.calls.append("hide")
        self.shown = False

    def toggle(self):
        self.hide() if self.shown else self.show()


def _tray(**handlers):
    backend = FakeBackend()
    handlers.setdefault("console", FakeConsole())
    t = tray.start({"enabled": True}, name="Stella", backend=backend, log=lambda m: None, **handlers)
    assert t is not None
    return t, backend


# ---------------------------------------------------------------------- when she shows an icon

def test_auto_means_windows_only():
    assert tray.wanted({"enabled": "auto"}, platform="win32") is True
    assert tray.wanted({}, platform="win32") is True                 # no tray section: auto
    assert tray.wanted({"enabled": "auto"}, platform="linux") is False
    assert tray.wanted({"enabled": True}, platform="linux") is True
    assert tray.wanted({"enabled": False}, platform="win32") is False
    assert tray.wanted({"enabled": "false"}, platform="win32") is False


def test_no_tray_flag_wins():
    assert tray.wanted({"enabled": True}, no_tray=True, platform="win32") is False


def test_not_wanted_means_no_icon_and_no_noise():
    said = []
    assert tray.start({"enabled": False}, name="Stella", backend=FakeBackend(), log=said.append) is None
    assert said == []


def test_missing_pystray_carries_on_without_the_icon(monkeypatch):
    fake_pil = types.ModuleType("PIL")
    fake_pil.Image, fake_pil.ImageDraw = object(), object()
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "pystray", None)       # import pystray -> ImportError
    monkeypatch.setattr(tray.sys, "platform", "win32")
    said = []
    assert tray.start({"enabled": "auto"}, name="Stella", log=said.append) is None
    assert len(said) == 1
    assert "tray icon: off" in said[0] and "pip install pystray Pillow" in said[0]


def test_missing_pillow_says_how_to_get_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setattr(tray.sys, "platform", "win32")
    said = []
    assert tray.start({"enabled": True}, name="Stella", log=said.append) is None
    assert said and "Pillow" in said[0] and "pip install" in said[0]


def test_a_broken_icon_never_stops_boot():
    class Broken(FakeBackend):
        def start(self, *a):
            raise RuntimeError("no taskbar")
    said = []
    assert tray.start({"enabled": True}, name="Stella", backend=Broken(), log=said.append) is None
    assert "no taskbar" in said[0]


def test_hide_console_option_hides_it_at_boot():
    con = FakeConsole()
    said = []
    t = tray.start({"enabled": True, "hide_console": True}, name="Stella", backend=FakeBackend(),
                   log=said.append, console=con)
    assert t is not None and con.calls == ["hide"]
    assert "console is hidden" in said[0]
    t.stop(show_console=True)                 # after a crash: the console comes back so the error shows
    assert con.calls == ["hide", "show"] and t.backend.stopped


# ---------------------------------------------------------------------- the menu

def test_menu_items_call_the_right_handlers():
    calls = []
    t, b = _tray(open_page=lambda: calls.append("page"), toggle_mute=lambda: calls.append("mute"),
                 restart=lambda: calls.append("restart"), quit=lambda: calls.append("quit"))
    assert [i.text() for i in b.shown()] == ["Open her page", "Mute mic", "Hide console", "Restart", "Quit"]
    assert b.item("Open her page").default                 # double-clicking the icon opens her page
    b.click("Open her page")
    b.click("Mute mic")
    b.click("Quit")
    assert calls == ["page", "mute", "quit"]


def test_quit_and_restart_only_count_once():
    calls = []
    t, b = _tray(restart=lambda: calls.append("restart"), quit=lambda: calls.append("quit"),
                 toggle_mute=lambda: calls.append("mute"))
    b.click("Restart")
    assert not b.item("Quit").enabled() and not b.item("Mute mic").enabled()   # greyed out while she signs off
    b.item("Quit").action()                  # a click that slipped in anyway does nothing
    assert calls == ["restart"]
    assert b.refreshes >= 1


def test_lines_without_a_handler_are_greyed_out():
    t, b = _tray()
    for text in ("Open her page", "Mute mic", "Restart", "Quit"):
        assert not b.item(text).enabled(), text


def test_mute_shows_a_check_mark():
    muted = {"on": False}
    t, b = _tray(toggle_mute=lambda: muted.update(on=not muted["on"]), is_muted=lambda: muted["on"])
    assert b.item("Mute mic").checked() is False
    b.click("Mute mic")
    assert b.item("Mute mic").checked() is True


def test_console_toggle():
    con = FakeConsole(shown=True)
    t, b = _tray(console=con)
    b.click("Hide console")
    assert con.calls == ["hide"]
    b.click("Show console")
    assert con.calls == ["hide", "show"]


def test_closing_the_console_takes_the_icon_away():
    class Closable(FakeConsole):
        def on_close(self, fn):
            self.close = fn
            return True

    class Hideable(FakeBackend):
        hidden = False

        def hide(self):
            self.hidden = True

    con, backend = Closable(), Hideable()
    tray.start({"enabled": True}, name="Stella", backend=backend, log=lambda m: None, console=con)
    con.close()                             # Windows: the console's X was clicked
    assert backend.hidden


def test_console_line_is_hidden_where_there_is_no_console_window():
    t, b = _tray(console=tray.ConsoleWindow())      # not Windows here: nothing to show or hide
    assert not tray.ConsoleWindow().available
    assert all("console" not in i.text() for i in b.shown())


# ---------------------------------------------------------------------- the tooltip

def test_tooltip_words():
    assert tray.tooltip("Stella", "idle", False) == "Stella: waiting"
    assert tray.tooltip("Stella", "listening", False) == "Stella: listening"
    assert tray.tooltip("Stella", "hearing", False) == "Stella: listening"
    assert tray.tooltip("Stella", "thinking", False) == "Stella: thinking"
    assert tray.tooltip("Stella", "speaking", False) == "Stella: talking"
    assert tray.tooltip("Stella", "idle", True) == "Stella: muted"
    assert tray.tooltip("Stella", "speaking", True) == "Stella: talking (mic muted)"
    assert len(tray.tooltip("S" * 300, "idle", False)) <= 127


def test_tooltip_follows_her_state_through_the_bus():
    t, b = _tray()
    bus = Bus()
    bus.watch(t.on_event)
    assert b.started == ("Stella", "Stella: starting up")
    bus.emit("state", state="idle")
    bus.emit("state", state="listening", seconds=5.0)
    bus.emit("state", state="thinking")
    bus.emit("state", state="speaking")
    bus.emit("mute", on=True)
    bus.emit("state", state="idle")
    for _ in range(5):
        bus.emit("level", mic=0.1, voice=0.2)     # 15 a second while she talks: never touches the tooltip
    bus.emit("state", state="idle")               # same text again: no update
    assert b.titles == ["Stella: starting up", "Stella: waiting", "Stella: listening", "Stella: thinking",
                        "Stella: talking", "Stella: talking (mic muted)", "Stella: muted"]
    assert bus.muted is True


def test_a_broken_watcher_never_breaks_the_bus():
    bus = Bus()
    bus.watch(lambda e: 1 / 0)
    q = bus.subscribe()
    bus.emit("state", state="idle")
    assert q.get_nowait()["state"] == "idle"


# ---------------------------------------------------------------------- what the buttons do in the loops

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

    def stream_reply(self, text, nudge=""):
        self.heard.append(text)
        yield "Sure thing."


class FakeSTT:
    def transcribe(self, audio):
        return audio


class FakeListener:
    instance = None

    def __init__(self, events, vad, detector, **kw):
        self.events, self.calls, self.muted = events, [], False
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
        threading.Event().wait()
        return iter(())


CFG = {
    "assistant": {"name": "Stella"},
    "debug": {"show_timings": False},
    "tts": {"fast_start": True},
    "audio": {"silence_seconds": 0.6},
    "wake": {"mode": "name", "follow_up_seconds": 6, "sounds": True},
    "vad": {"threshold": 0.5},
}


def _hands_free(monkeypatch):
    monkeypatch.setattr(listener_mod, "Listener", FakeListener)
    monkeypatch.setattr(vad_mod, "load_vad", lambda: vad_mod.EnergyVAD())
    monkeypatch.setattr(sys, "stdin", BlockingStdin())
    FakeListener.instance = None
    speaker, brain, bus = FakeSpeaker(), FakeBrain(), Bus()
    st = core.Stella(CFG, brain, speaker, bus=bus)
    events = queue.Queue()
    t = threading.Thread(target=modes.run_hands_free, args=(st, FakeSTT(), None, events), daemon=True)
    t.start()
    while FakeListener.instance is None:
        pass
    return st, brain, speaker, bus, events, t


def test_mute_toggles_the_flag_the_listener_reads(monkeypatch):
    st, brain, speaker, bus, ev, t = _hands_free(monkeypatch)
    lis = FakeListener.instance
    ev.put(("mute", None))                 # the tray icon flips it
    ev.put(("typed", "still here?"))       # typing works while muted...
    ev.put(("mute", False))
    ev.put(("typed", "and now?"))
    ev.put(("quit", None))
    t.join(timeout=5)
    assert not t.is_alive()
    assert brain.heard == ["still here?", "and now?"]
    # ...but no follow-up listening after her answer while muted; after unmuting it's back
    assert lis.calls == [("idle",), ("idle",),                       # start, then muted
                         ("pause",), ("idle",),                      # answered, straight back to waiting
                         ("idle",),                                  # unmuted
                         ("pause",), ("capture", 6.0),               # answered, follow-up window
                         ("pause",), ("stop",)]                      # quit
    assert bus.muted is False and st.muted is False and lis.muted is False


def test_mute_sets_the_listener_and_tells_the_page(monkeypatch):
    st, brain, speaker, bus, ev, t = _hands_free(monkeypatch)
    seen = []
    bus.watch(lambda e: seen.append(e) if e["type"] == "mute" else None)
    ev.put(("mute", True))
    ev.put(("quit", None))
    t.join(timeout=5)
    assert FakeListener.instance.muted is True and st.muted is True
    assert seen and seen[0]["on"] is True and bus.muted is True


def test_quit_signs_off_like_goodbye(monkeypatch):
    st, brain, speaker, bus, ev, t = _hands_free(monkeypatch)
    ev.put(("quit", None))
    t.join(timeout=5)
    assert not t.is_alive()
    assert st.exit_reason == "quit"
    assert st.last_sign_off in core.SIGN_OFFS                       # a normal "goodbye" sign-off
    n = len(re.split(r"(?<=[.!?])\s+", st.last_sign_off))
    assert " ".join(speaker.said[-n:]) == st.last_sign_off
    assert bus.state == "offline"
    assert FakeListener.instance.calls[-1] == ("stop",)


def test_restart_signs_off_and_asks_to_restart(monkeypatch):
    st, brain, speaker, bus, ev, t = _hands_free(monkeypatch)
    ev.put(("quit", "restart"))
    t.join(timeout=5)
    assert st.exit_reason == "restart"
    assert st.last_sign_off == core.RESTART_LINE
    assert core.RESTART_LINE.split(". ")[0] + "." in speaker.said


def test_quit_mid_reply_keeps_what_she_said_in_the_log():
    logged = []

    class Log:
        def add(self, user, reply, tools):
            logged.append((user, reply))

    st = core.Stella(CFG, FakeBrain(), FakeSpeaker(), log=Log())
    st.cut_info = {"user": "tell me a story", "heard": "Once upon a", "unspoken": ["time."], "tools": []}
    modes.leave(st, "quit")
    assert logged == [("tell me a story", "Once upon a")]
    assert st.cut_info is None


def test_quit_works_in_text_mode_too(monkeypatch):
    monkeypatch.setattr(sys, "stdin", BlockingStdin())
    speaker = FakeSpeaker()
    st = core.Stella(CFG, FakeBrain(), speaker)
    ev = queue.Queue()
    t = threading.Thread(target=modes.run_text, args=(st, ev), daemon=True)
    t.start()
    ev.put(("mute", None))                 # no mic in --text mode: ignored
    ev.put(("quit", None))
    t.join(timeout=5)
    assert not t.is_alive() and st.exit_reason == "quit" and speaker.said


def test_muted_listener_ignores_the_wake_word_but_still_records_on_request():
    class AlwaysWake:
        name = "test"

        def feed(self, frame):
            return 1.0

        def reset(self):
            pass

    ev = queue.Queue()
    lis = listener_mod.Listener(ev, vad_mod.EnergyVAD(), AlwaysWake())
    frame = np.zeros(vad_mod.FRAME, dtype=np.float32)
    lis.muted = True
    lis.idle()
    lis.process(frame)
    lis.speaking()                          # no talking over her either
    lis.process(np.full(vad_mod.FRAME * 20, 0.5, dtype=np.float32))
    assert ev.empty()
    lis.capture(timeout=0.05)               # the page's mic button: recording still works
    lis.process(np.zeros(vad_mod.FRAME * 5, dtype=np.float32))
    assert ev.get_nowait() == ("timeout", None)
    lis.muted = False
    lis.idle()
    lis.process(frame)
    assert ev.get_nowait()[0] == "wake"
