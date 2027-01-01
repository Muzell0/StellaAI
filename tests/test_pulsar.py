"""Pulsar tools against a fake Pulsar that answers like the real one (routes and replies copied from
Pulsar's pulsar/routes/api.py). No real Pulsar, browser, or internet needed."""

import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stella.tools import ToolBox, pulsar  # noqa: E402

SONG = {"id": "yt:abc", "source": "youtube", "title": "Blinding Lights", "artists": ["The Weeknd"],
        "album": "After Hours", "duration": 200.0}


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class FakePulsar:
    """Just enough of Pulsar's API, with the same shapes and "say" lines."""

    def __init__(self, token=""):
        self.token = token
        self.calls = []
        self.current = None
        self.playing = False
        self.volume = 1.0
        self.has_output = True
        self.port = free_port()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _body(self):
                n = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(n)) if n else None

            def _auth(self):
                if fake.token and self.headers.get("X-Pulsar-Token") != fake.token:
                    self._send(401, {"detail": "Missing or wrong token"})
                    return False
                return True

            def do_GET(self):
                url = urlsplit(self.path)
                fake.calls.append(("GET", url.path, parse_qs(url.query)))
                if not self._auth():
                    return
                if url.path == "/api/info":
                    return self._send(200, {"name": "Pulsar", "version": "0.9.8", "auth": bool(fake.token)})
                if url.path == "/api/now-playing":
                    if not fake.current:
                        return self._send(200, {"playing": False, "say": "Nothing's playing right now."})
                    verb = "Playing" if fake.playing else "Paused on"
                    t = fake.current
                    return self._send(200, {"playing": fake.playing, "track": t,
                                            "say": f"{verb} {t['title']} by {', '.join(t['artists'])}."})
                if url.path == "/api/player":
                    return self._send(200, {"volume": fake.volume, "playing": fake.playing, "current": fake.current})
                if url.path == "/api/search":
                    q = parse_qs(url.query).get("q", [""])[0]
                    tracks = [] if q == "zzzz" else [SONG, {**SONG, "id": "yt:def", "title": "Save Your Tears", "album": None}]
                    return self._send(200, {"tracks": tracks})
                return self._send(404, {"detail": "Not Found"})

            def do_POST(self):
                body = self._body()
                fake.calls.append(("POST", self.path, body))
                if not self._auth():
                    return
                ack = {"ok": True, "has_output": fake.has_output, "version": 1}
                if self.path == "/api/play-query":
                    if body["query"] == "nothing at all":
                        return self._send(404, {"detail": f"Couldn't find anything for '{body['query']}'"})
                    fake.current, fake.playing = SONG, True
                    say = {"next": "Blinding Lights by The Weeknd is up next.",
                           "queue": "Added Blinding Lights by The Weeknd to the queue."}.get(
                        body["mode"], "Playing Blinding Lights by The Weeknd.")
                    if not fake.has_output:
                        say = "Queued Blinding Lights, but no Pulsar tab is open to play it."
                    return self._send(200, {"ok": True, "track": SONG, "queued": 26 if body["radio"] else 1,
                                            "has_output": fake.has_output, "say": say})
                if self.path == "/api/player/volume":
                    fake.volume = max(0.0, min(1.0, float(body["value"])))
                    return self._send(200, ack)
                action = self.path.removeprefix("/api/player/")
                if action in ("pause", "resume", "toggle", "next", "previous"):
                    fake.playing = {"pause": False, "resume": True, "toggle": not fake.playing}.get(action, True)
                    return self._send(200, ack)
                return self._send(404, {"detail": f"Unknown action: {action}"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://localhost:{self.port}"     # localhost is turned into 127.0.0.1 by the tools

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def fake():
    f = FakePulsar()
    yield f
    f.stop()


def box_for(url, **extra):
    return ToolBox({"groups": [], "pulsar": {"enabled": True, "url": url, "timeout": 5, **extra}})


# ---------- config ----------

def test_off_by_default():
    from stella.config import load_config
    cfg = load_config(ROOT / "config.yaml", local=ROOT / "no-such-local.yaml")
    assert cfg["tools"]["pulsar"]["enabled"] is False
    assert not any(n.startswith("pulsar_") for n in ToolBox(cfg["tools"]).tools)
    assert not any(n.startswith("pulsar_") for n in ToolBox({}).tools)


def test_settings_from_config_and_env(monkeypatch):
    monkeypatch.delenv("PULSAR_TOKEN", raising=False)
    s = pulsar.settings({"pulsar": {"enabled": True, "url": "localhost:9000/"}})
    assert s["url"] == "http://127.0.0.1:9000" and s["token"] == ""
    monkeypatch.setenv("PULSAR_TOKEN", "secret-from-env")
    assert pulsar.settings({"pulsar": {}})["token"] == "secret-from-env"
    assert pulsar.settings({})["url"] == pulsar.DEFAULT_URL


def test_tools_show_up_when_enabled(fake):
    names = set(box_for(fake.url).tools)
    assert {"pulsar_play", "pulsar_control", "pulsar_now_playing", "pulsar_volume", "pulsar_search"} <= names


# ---------- the tools ----------

def test_play_now_next_queue_and_radio(fake):
    box = box_for(fake.url)
    assert box.run("pulsar_play", {"query": "blinding lights"}) == "Playing Blinding Lights by The Weeknd."
    assert fake.calls[-1] == ("POST", "/api/play-query", {"query": "blinding lights", "mode": "now", "radio": False})
    assert "up next" in box.run("pulsar_play", {"query": "blinding lights", "when": "next"})
    assert "to the queue" in box.run("pulsar_play", {"query": "blinding lights", "when": "queue"})
    out = box.run("pulsar_play", {"query": "the weeknd", "radio": True})
    assert fake.calls[-1][2]["radio"] is True and out.endswith("Plus 25 more like it.")
    box.run("pulsar_play", {"query": "x", "when": "sometime"})
    assert fake.calls[-1][2]["mode"] == "now"                     # unknown "when" falls back to now
    assert box.run("pulsar_play", {"query": "  "}).startswith("error")


def test_play_explains_when_nothing_matches_or_no_tab_is_open(fake):
    box = box_for(fake.url)
    assert box.run("pulsar_play", {"query": "nothing at all"}) == "Couldn't find anything for 'nothing at all'"
    fake.has_output = False
    assert "no Pulsar tab is open" in box.run("pulsar_play", {"query": "blinding lights"})


def test_controls_and_now_playing(fake):
    box = box_for(fake.url)
    assert box.run("pulsar_now_playing", {}) == "Nothing's playing right now."
    box.run("pulsar_play", {"query": "blinding lights"})
    assert box.run("pulsar_control", {"action": "pause"}) == "Paused."
    assert box.run("pulsar_now_playing", {}) == "Paused on Blinding Lights by The Weeknd."
    assert box.run("pulsar_control", {"action": "resume"}) == "Back on."
    assert box.run("pulsar_control", {"action": "next"}) == "Playing Blinding Lights by The Weeknd."
    assert ("POST", "/api/player/next", None) in fake.calls
    assert box.run("pulsar_control", {"action": "previous"}).startswith("Playing")
    assert box.run("pulsar_control", {"action": "toggle"}).startswith("Paused on")
    assert box.run("pulsar_control", {"action": "explode"}).startswith("error")
    fake.has_output = False
    assert "No Pulsar tab is open" in box.run("pulsar_control", {"action": "resume"})


def test_volume_exact_and_relative(fake):
    box = box_for(fake.url)
    assert box.run("pulsar_volume", {"percent": 40}) == "Pulsar's volume is at 40."
    assert fake.calls[-1] == ("POST", "/api/player/volume", {"value": 0.4})
    assert box.run("pulsar_volume", {"change": -15}) == "Pulsar's volume is at 25."
    assert box.run("pulsar_volume", {"change": 500}) == "Pulsar's volume is at 100."
    assert box.run("pulsar_volume", {"percent": -3}) == "Pulsar's volume is at 0."
    assert box.run("pulsar_volume", {}).startswith("error")


def test_search_lists_without_playing(fake):
    box = box_for(fake.url)
    out = box.run("pulsar_search", {"query": "the weeknd"})
    assert out.splitlines() == ["Top results for 'the weeknd':",
                                "1. Blinding Lights by The Weeknd (After Hours)",
                                "2. Save Your Tears by The Weeknd"]
    assert fake.calls[-1] == ("GET", "/api/search", {"q": ["the weeknd"]})
    assert not any(c[1] == "/api/play-query" for c in fake.calls)
    assert "found nothing" in box.run("pulsar_search", {"query": "zzzz"})


# ---------- when things go wrong ----------

def test_pulsar_not_running():
    box = box_for(f"http://127.0.0.1:{free_port()}")
    for name, args in (("pulsar_play", {"query": "x"}), ("pulsar_now_playing", {}),
                       ("pulsar_control", {"action": "pause"}), ("pulsar_volume", {"percent": 5})):
        assert box.run(name, args).startswith("Pulsar isn't running")


def test_token_goes_in_the_header_from_env(monkeypatch):
    f = FakePulsar(token="from-pulsar-toml")
    try:
        monkeypatch.delenv("PULSAR_TOKEN", raising=False)
        pulsar._clients.clear()
        assert "PULSAR_TOKEN" in box_for(f.url).run("pulsar_now_playing", {})
        monkeypatch.setenv("PULSAR_TOKEN", "from-pulsar-toml")
        assert box_for(f.url).run("pulsar_now_playing", {}) == "Nothing's playing right now."
    finally:
        f.stop()
        pulsar._clients.clear()


def test_something_else_on_the_port_is_called_out():
    """Like another app answering on Pulsar's port instead of Pulsar."""

    class NotPulsar(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = b'{"error": "not found"}'
            self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET

    port = free_port()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), NotPulsar)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{port}"
        assert "isn't Pulsar" in box_for(url).run("pulsar_now_playing", {})
        assert "not Pulsar" in pulsar.check({"pulsar": {"url": url}})
    finally:
        httpd.shutdown()


def test_boot_check_and_port_clash(fake):
    assert pulsar.check({"pulsar": {"url": fake.url}}).startswith("connected to Pulsar 0.9.8")
    assert "not running" in pulsar.check({"pulsar": {"url": f"http://127.0.0.1:{free_port()}"}})
    on = {"enabled": True, "url": "http://127.0.0.1:8765"}
    # Pulsar keeps 8765 and her page defaults to 8766: no clash out of the box
    assert pulsar.port_clash({"tools": {"pulsar": on}, "web": {}}) is None
    assert pulsar.port_clash({"tools": {"pulsar": on}, "web": {"port": 8766}}) is None
    # only if he sets them equal: his web.port on Pulsar's port, or Pulsar moved onto hers
    assert "take web.port out of config.local.yaml" in pulsar.port_clash({"tools": {"pulsar": on}, "web": {"port": 8765}})
    moved = {**on, "url": "http://localhost:8766"}
    assert "put Pulsar back on 8765" in pulsar.port_clash({"tools": {"pulsar": moved}, "web": {}})
    assert pulsar.port_clash({"tools": {"pulsar": on}, "web": {"enabled": False}}) is None
    assert pulsar.port_clash({"tools": {"pulsar": {**on, "url": "http://192.168.1.9:8765"}}, "web": {}}) is None
    assert pulsar.port_clash({"tools": {"pulsar": {**on, "enabled": False}}, "web": {}}) is None
