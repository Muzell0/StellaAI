"""Her chats: the store (files, titles, search, damaged files), the open chat and the brain's memory of it,
and switching chats from the page while she's still replying (queued, so nothing gets mixed up)."""

import json
import queue
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella import core, modes  # noqa: E402
from stella.chats import ChatSession, ChatStore, auto_title, valid_id  # noqa: E402
from stella.web import Bus, WebText  # noqa: E402


class Brain:
    """Just enough brain: a history list and history_turns."""
    def __init__(self, turns=12):
        self.history, self.history_turns = [], turns


def make(tmp_path, turns=12, bus=None):
    lines = []
    store = ChatStore(tmp_path / "chats", log=lines.append)
    brain = Brain(turns)
    return store, ChatSession(store, brain, bus=bus), brain, lines


# ---------------------------------------------------------------- titles and ids

@pytest.mark.parametrize("text, title", [
    ("what's the weather like tomorrow in Philly?", "What's the weather like tomorrow in"),
    ("Hey Stella, set a timer for pizza", "Set a timer for pizza"),
    ("stella: remind me about **EMT** class", "Remind me about EMT class"),
    ("um okay so how do I fix my GPU", "How do I fix my GPU"),
    ("   ", "New chat"),
    ("hi", "New chat"),
    ("x" * 200, "X" + "x" * 59),
])
def test_auto_title(text, title):
    assert auto_title(text, "Stella") == title


def test_ids_are_safe_file_names():
    store = ChatStore(Path("/nonexistent"))
    assert valid_id("20270101-041233-9f3a1c")
    for bad in ("../../etc/passwd", "", None, "a/b", "ABC123DEF", "x" * 80, "..", "state"):
        assert not valid_id(bad)
    with pytest.raises(ValueError):
        store._path("../evil")


# ---------------------------------------------------------------- the store

def test_messages_are_saved_and_reload(tmp_path):
    store, _, _, _ = make(tmp_path)
    chat = store.create()
    assert chat["title"] == "New chat" and chat["count"] == 0
    store.add(chat["id"], "user", "How far is the moon?", via="voice", name="Stella")
    store.add(chat["id"], "assistant", "About 384,000 km.",
              tools=[{"name": "web_search", "args": {"query": "moon"}, "result": "r" * 5000}])
    again = ChatStore(tmp_path / "chats").get(chat["id"])
    assert again["title"] == "How far is the moon"
    user, her = again["messages"]
    assert (user["role"], user["text"], user["via"], user["id"]) == ("user", "How far is the moon?", "voice", 1)
    assert her["tools"][0]["name"] == "web_search" and len(her["tools"][0]["result"]) == 1500
    assert her["id"] == 2 and her["time"] >= user["time"]
    files = [p.name for p in (tmp_path / "chats").iterdir()]
    assert files == [f"{chat['id']}.json"]                           # no temp files left behind


def test_rename_sticks_and_beats_the_auto_title(tmp_path):
    store, _, _, _ = make(tmp_path)
    chat = store.create()
    assert store.rename(chat["id"], "  Moon \n stuff ")
    store.add(chat["id"], "user", "How far is the moon?")
    assert store.get(chat["id"])["title"] == "Moon stuff"
    assert not store.rename(chat["id"], "   ") and not store.rename("20990101-000000-aaaaaa", "x")


def test_newest_first_and_delete(tmp_path):
    store, _, _, _ = make(tmp_path)
    a, b = store.create(when=1000), store.create(when=2000)
    store.add(a["id"], "user", "later message", when=3000)
    assert [c["id"] for c in store.list()] == [a["id"], b["id"]]
    assert store.delete(b["id"]) and not store.delete(b["id"])
    assert [c["id"] for c in ChatStore(tmp_path / "chats").list()] == [a["id"]]


def test_a_damaged_file_is_skipped_with_one_line(tmp_path):
    store, _, _, _ = make(tmp_path)
    good = store.create()
    store.add(good["id"], "user", "still here")
    folder = tmp_path / "chats"
    (folder / "20270101-000000-badbad.json").write_text("{not json", encoding="utf-8")
    (folder / "20270101-000001-badbad.json").write_text(json.dumps({"title": "no messages"}), encoding="utf-8")
    (folder / "20270101-000002-badbad.json").write_bytes(b"\xff\xfe\x00junk")
    (folder / "state.json").write_text("garbage", encoding="utf-8")
    lines = []
    fresh = ChatStore(folder, log=lines.append)
    assert [c["id"] for c in fresh.list()] == [good["id"]]
    assert len(lines) == 3 and all(line.startswith("[chats] skipped a damaged chat file") for line in lines)
    assert fresh.last_active(6) is None                              # a broken state file just means "none"


def test_history_is_whole_exchanges_and_respects_history_turns(tmp_path):
    store, _, _, _ = make(tmp_path)
    c = store.create()["id"]
    for i in range(5):
        store.add(c, "user", f"q{i}")
        store.add(c, "assistant", f"a{i}")
    store.add(c, "announce", "Your pizza timer is done.")
    store.add(c, "user", "unanswered")                              # she drew a blank on this one
    assert store.history(c, 2) == [{"role": "user", "content": "q3"}, {"role": "assistant", "content": "a3"},
                                   {"role": "user", "content": "q4"}, {"role": "assistant", "content": "a4"}]
    assert len(store.history(c, 12)) == 10 and store.history(c, 0) == []


def test_search_finds_words_anywhere_with_a_snippet(tmp_path):
    store, _, _, _ = make(tmp_path)
    a = store.create()["id"]
    store.add(a, "user", "what should I eat tonight")
    store.add(a, "assistant", "Kyuramen is close and you wanted to try their tonkotsu ramen. " + "filler " * 40)
    b = store.create()["id"]
    store.add(b, "user", "fix my ramen recipe")
    store.rename(b, "Recipe Reel")
    hits = store.search("RAMEN")
    assert {h["id"] for h in hits} == {a, b}
    hit = next(h for h in hits if h["id"] == a)
    assert hit["message"] == 2 and "ramen" in hit["snippet"].lower() and len(hit["snippet"]) < 200
    assert [h["id"] for h in store.search("tonkotsu kyuramen")] == [a]      # every word must be there
    assert [h["id"] for h in store.search("recipe reel")] == [b]            # titles count too
    assert store.search("") == [] and store.search("nothing like this") == []


# ---------------------------------------------------------------- the open chat

def test_new_chat_is_only_saved_once_he_says_something(tmp_path):
    bus = Bus()
    q = bus.subscribe()
    store, session, brain, _ = make(tmp_path, bus=bus)
    brain.history = [{"role": "user", "content": "old"}, {"role": "assistant", "content": "stuff"}]
    session.new()
    assert brain.history == [] and session.active is None and len(store) == 0
    event = q.get_nowait()
    assert event["type"] == "chat" and event["id"] is None and event["messages"] == []
    session.record("Set a timer for pizza", "Done, 12 minutes.", [("set_timer", {"minutes": 12}, "ok")], via="phone")
    chat = store.get(session.active)
    assert chat["title"] == "Set a timer for pizza"
    assert [m["role"] for m in chat["messages"]] == ["user", "assistant"]
    assert chat["messages"][0]["via"] == "phone" and chat["messages"][1]["tools"][0]["name"] == "set_timer"


def test_switching_swaps_the_brains_memory(tmp_path):
    store, session, brain, _ = make(tmp_path, turns=1)
    session.record("first chat question", "first chat answer")
    first = session.active
    session.new()
    session.record("second chat question", "second chat answer")
    session.record("second chat again", "second answer again")
    second = session.active
    assert session.open(first)
    assert brain.history == [{"role": "user", "content": "first chat question"},
                             {"role": "assistant", "content": "first chat answer"}]
    assert session.open(second)
    assert [m["content"] for m in brain.history] == ["second chat again", "second answer again"]   # history_turns
    assert not session.open("20990101-000000-aaaaaa") and session.active == second


def test_boot_reopens_a_recent_chat_only(tmp_path):
    store, session, brain, _ = make(tmp_path)
    session.record("hello there", "hi")
    _, again, brain2, _ = make(tmp_path)
    assert again.resume(6) and again.active == session.active and len(brain2.history) == 2
    chat = json.loads((tmp_path / "chats" / f"{session.active}.json").read_text())
    chat["updated"] = time.time() - 7 * 3600
    (tmp_path / "chats" / f"{session.active}.json").write_text(json.dumps(chat))
    _, later, brain3, _ = make(tmp_path)
    assert not later.resume(6) and later.active is None and brain3.history == []
    _, never, _, _ = make(tmp_path)
    assert not never.resume(0)


def test_first_run_adopts_the_old_resumed_conversation(tmp_path):
    store, session, brain, _ = make(tmp_path)
    session.adopt([{"role": "user", "content": "what's up"}, {"role": "assistant", "content": "not much"}])
    assert brain.history[1]["content"] == "not much"
    assert store.get(session.active)["messages"][0]["text"] == "what's up"


def test_regenerate_drops_her_last_reply_from_chat_and_memory(tmp_path):
    store, session, brain, _ = make(tmp_path)
    assert session.take_for_regenerate() is None
    session.record("tell me a joke", "Why did the GPU cross the road?", via="voice")
    brain.history = store.history(session.active, 12)
    session.announce("Your pizza timer is done.")
    assert session.take_for_regenerate() == ("tell me a joke", "voice")
    assert brain.history == [] and store.get(session.active)["messages"] == []
    assert session.take_for_regenerate() is None


def test_deleting_the_open_chat_starts_fresh(tmp_path):
    store, session, brain, _ = make(tmp_path)
    session.record("a", "b")
    brain.history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    other = store.create()["id"]
    assert session.command({"action": "delete", "id": other}) and session.active is not None
    assert session.command({"action": "delete", "id": session.active})
    assert session.active is None and brain.history == [] and len(store) == 0
    assert not session.command({"action": "open", "id": "../x"}) and not session.command("junk")


# ---------------------------------------------------------------- the main loop: switching mid-reply

class FakeSpeaker:
    on_first_audio = None
    def say(self, text): pass
    def wait(self): pass
    def chime(self, kind): pass


LONG = "The answer is forty two, and it took a very long time to work that out."


class SlowBrain:
    """Writes its reply slowly, so the page has time to ask for a switch mid-reply."""
    def __init__(self):
        self.history, self.history_turns, self.last_stats, self.last_tool_calls = [], 12, {}, []
        self.started = threading.Event()

    def stream_reply(self, text, nudge=""):
        self.started.set()
        for word in LONG.split(" "):       # more than the 6 words she holds back to check for replays
            time.sleep(0.05)
            yield word + " "
        self.history += [{"role": "user", "content": text}, {"role": "assistant", "content": LONG}]

    def remember(self, user_text, reply):
        if reply:
            self.history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": reply}]


class NoStdin:
    def __iter__(self):
        threading.Event().wait()
        return iter(())


def run_loop(tmp_path, monkeypatch, brain):
    monkeypatch.setattr(sys, "stdin", NoStdin())
    cfg = {"assistant": {"name": "Stella"}, "debug": {}, "tts": {}}
    bus = Bus()
    st = core.Stella(cfg, brain, FakeSpeaker(), bus=bus)
    store = ChatStore(tmp_path / "chats")
    st.chats = ChatSession(store, brain, bus=bus)
    events = queue.Queue()
    t = threading.Thread(target=modes.run_text, args=(st, events), daemon=True)
    t.start()
    return st, store, events, t, bus


def wait_for(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_switching_chats_mid_reply_never_mixes_them_up(tmp_path, monkeypatch):
    brain = SlowBrain()
    st, store, events, t, _ = run_loop(tmp_path, monkeypatch, brain)
    other = store.create()["id"]
    store.add(other, "user", "older question")
    store.add(other, "assistant", "older answer")
    events.put(("web", WebText("what is the answer", "phone")))
    assert brain.started.wait(3)
    events.put(("chat", {"action": "open", "id": other}))             # clicked another chat while she's replying
    assert wait_for(lambda: st.chats.active == other)
    first = next(c["id"] for c in store.list() if c["id"] != other)
    msgs = store.get(first)["messages"]
    assert [(m["role"], m["text"]) for m in msgs] == [("user", "what is the answer"),
                                                      ("assistant", LONG)]
    assert msgs[0]["via"] == "phone"
    assert brain.history == [{"role": "user", "content": "older question"},
                             {"role": "assistant", "content": "older answer"}]       # the other chat, untouched
    assert len(store.get(other)["messages"]) == 2
    events.put(("eof", None))
    t.join(3)


def test_the_web_route_queues_the_switch_instead_of_doing_it(tmp_path):
    from test_web import free_port, post
    from stella.web import WebServer
    store = ChatStore(tmp_path / "chats")
    brain = Brain()
    session = ChatSession(store, brain)
    session.record("keep me", "kept")
    kept = session.active
    other = store.create()["id"]
    inbox = queue.Queue()
    web = WebServer({"port": free_port()}, Bus(), inbox, hello=lambda: {}, timers=lambda: [], chats=session)
    web.start()
    try:
        assert post(web.url + "/api/chats/open", {"id": other}, {"X-Stella": "1"})[0] == 200
        assert session.active == kept                                 # nothing changed yet...
        assert inbox.get_nowait() == ("chat", {"action": "open", "id": other})   # ...the main loop will do it
        assert post(web.url + "/api/chats/delete", {"id": other}, {"X-Stella": "1"})[0] == 200
        assert inbox.get_nowait() == ("chat", {"action": "delete", "id": other}) and store.get(other)
    finally:
        web.stop()


def test_stop_button_keeps_what_the_page_showed(tmp_path, monkeypatch):
    brain = SlowBrain()
    st, store, events, t, bus = run_loop(tmp_path, monkeypatch, brain)
    q = bus.subscribe()
    events.put(("web", WebText("count slowly")))
    seen = []

    def two_tokens():
        while True:
            try:
                e = q.get_nowait()
            except queue.Empty:
                return False
            seen.append(e)
            if sum(x["type"] == "token" for x in seen) >= 8:
                return True
    assert wait_for(two_tokens)
    st.interrupt("page")                                              # what POST /api/stop does first
    events.put(("stop", None))
    assert wait_for(lambda: any(m["role"] == "assistant" for c in store.list()
                                for m in store.get(c["id"])["messages"]))
    chat = store.get(store.list()[0]["id"])
    her = chat["messages"][1]
    assert her["cut"] is True and her["text"].startswith("The answer") and "out." not in her["text"]
    assert st.cut_info is None
    assert brain.history[-1]["content"] == her["text"]                  # her memory matches the page
    events.put(("eof", None))
    t.join(3)


def test_regenerate_from_the_loop_replaces_her_last_reply(tmp_path, monkeypatch):
    brain = SlowBrain()
    st, store, events, t, _ = run_loop(tmp_path, monkeypatch, brain)
    events.put(("web", WebText("what is the answer")))
    assert wait_for(lambda: len(store) == 1 and len(store.get(store.list()[0]["id"])["messages"]) == 2)
    events.put(("regen", None))
    assert wait_for(lambda: brain.started.is_set() and len(brain.history) == 2
                    and len(store.get(store.list()[0]["id"])["messages"]) == 2
                    and store.get(store.list()[0]["id"])["messages"][1]["id"] == 4)
    msgs = store.get(store.list()[0]["id"])["messages"]
    assert [m["text"] for m in msgs] == ["what is the answer", LONG]
    assert [m["role"] for m in brain.history] == ["user", "assistant"]
    events.put(("eof", None))
    t.join(3)
