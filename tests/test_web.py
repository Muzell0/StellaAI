"""The web page server: live events, typing from the page, and the safety checks. Real HTTP, no mocks."""

import json
import queue
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella import core  # noqa: E402
from stella.web import Bus, WebServer  # noqa: E402


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def server():
    bus, inbox = Bus(), queue.Queue()
    web = WebServer({"port": free_port()}, bus, inbox,
                    hello=lambda: {"name": "Stella", "user": "Angelo", "tools": ["get_time"]},
                    timers=lambda: [{"id": 1, "name": "pizza timer", "seconds": 60, "ends_at": time.time() + 60}])
    web.start()
    yield web, bus, inbox
    web.stop()


def post(url, body, headers=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=3) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def read_events(url, n, timeout=3.0):
    """Collect the first n SSE events from /events."""
    out = []
    with urllib.request.urlopen(url + "/events", timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
                if len(out) >= n:
                    break
    return out


def test_page_is_served(server):
    web, _, _ = server
    with urllib.request.urlopen(web.url + "/", timeout=3) as r:
        html = r.read().decode()
    assert r.status == 200 and "<title>Stella</title>" in html and "EventSource" in html


def test_typing_on_the_page_reaches_stella(server):
    web, _, inbox = server
    assert post(web.url + "/api/send", {"text": "  what time is it  "}, {"X-Stella": "1"}) == (200, {"ok": True})
    assert inbox.get_nowait() == ("web", "what time is it")
    assert post(web.url + "/api/listen", {}, {"X-Stella": "1"})[0] == 200
    assert inbox.get_nowait() == ("listen", None)


def test_other_websites_cant_send_commands(server):
    web, _, inbox = server
    assert post(web.url + "/api/send", {"text": "hi"})[0] == 403                       # no header
    assert post(web.url + "/api/send", {"text": "hi"},
                {"X-Stella": "1", "Origin": "https://evil.example"})[0] == 403         # wrong origin
    assert inbox.empty()
    assert post(web.url + "/api/send", {"text": "hi"}, {"X-Stella": "1", "Origin": web.url})[0] == 200


def test_live_events_with_history_replay(server):
    web, bus, _ = server
    bus.emit("user", text="earlier question", via="voice")
    bus.emit("reply", text="earlier answer", tools=[])
    bus.emit("level", mic=0.1, voice=0)            # not kept in history
    got = []
    t = threading.Thread(target=lambda: got.extend(read_events(web.url, 2)), daemon=True)
    t.start()
    time.sleep(0.3)
    bus.emit("state", state="listening")
    t.join(timeout=3)
    hello, live = got
    assert hello["type"] == "hello" and hello["user"] == "Angelo"
    assert [h["type"] for h in hello["history"]] == ["user", "reply"]
    assert live["type"] == "state" and live["state"] == "listening"


def test_timers_endpoint(server):
    web, _, _ = server
    with urllib.request.urlopen(web.url + "/api/timers", timeout=3) as r:
        assert json.loads(r.read())[0]["name"] == "pizza timer"


class FakeSpeaker:
    on_first_audio = None
    def say(self, text): pass
    def wait(self): pass
    def chime(self, kind): pass


class ToolBrain:
    """Pretends to search notes before answering, like the real brain does."""
    def __init__(self):
        self.on_tool, self.last_tool_calls, self.last_stats = None, [], {}

    def stream_reply(self, text, nudge=""):
        self.on_tool("start", "search_notes", {"query": text}, "")
        result = '[1] Note "Studio/Studio Brief": Read this before any Roblox task.'
        self.last_tool_calls = [("search_notes", {"query": text}, result)]
        self.on_tool("done", "search_notes", {"query": text}, result)
        yield "Your studio brief says "
        yield "read it first."


def test_stella_publishes_a_whole_turn():
    bus = Bus()
    q = bus.subscribe()
    cfg = {"assistant": {"name": "Stella"}, "debug": {}, "tts": {}}
    st = core.Stella(cfg, ToolBrain(), FakeSpeaker(), bus=bus)
    st.respond("studio rules", time.perf_counter(), via="typed")
    events = []
    while not q.empty():
        events.append(q.get_nowait())
    kinds = [(e["type"], e.get("state") or e.get("phase") or "") for e in events]
    assert kinds == [("user", ""), ("state", "thinking"), ("tool", "start"), ("tool", "done"),
                     ("token", ""), ("token", ""), ("reply", "")]
    reply = events[-1]
    assert reply["text"] == "Your studio brief says read it first."
    assert reply["tools"][0]["name"] == "search_notes"
    assert events[0]["via"] == "typed"


def test_page_opened_mid_reply_gets_the_hint_and_partial_text(server):
    web, bus, _ = server
    bus.emit("mode", mode="hands-free", hint='Say "Hey Stella"')
    bus.emit("user", text="tell me a story", via="voice")
    bus.emit("token", text="Once upon ")
    bus.emit("token", text="a time")
    hello = read_events(web.url, 1)[0]
    assert hello["hint"] == 'Say "Hey Stella"' and hello["partial"] == "Once upon a time"
    bus.emit("reply", text="Once upon a time, the end.", tools=[])
    assert read_events(web.url, 1)[0]["partial"] == ""
