"""The keychain remote: its HTTP endpoint (token, LAN only, lockout), and what each press does in the
hands-free loop. No ESP32, mic, or network beyond 127.0.0.1."""

import json
import queue
import socket
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stella import core, modes  # noqa: E402
import stella.listener as listener_mod  # noqa: E402
import stella.vad as vad_mod  # noqa: E402
from stella import remote  # noqa: E402
from stella.listener import FRAME_SECONDS, Listener  # noqa: E402
from stella.remote import RemoteError, RemoteServer, is_lan, make_token, remote_settings  # noqa: E402
from stella.vad import EnergyVAD  # noqa: E402

TOKEN = "t" * 24


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def call(port, path, method="POST", token=TOKEN, header="Authorization"):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method,
                                 data=b"" if method == "POST" else None)
    if token is not None:
        req.add_header(header, f"Bearer {token}" if header == "Authorization" else token)
    try:
        with urllib.request.urlopen(req, timeout=3) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture
def server():
    pressed = []
    port = free_port()
    srv = RemoteServer({"host": "127.0.0.1", "port": port, "token": TOKEN}, pressed.append,
                       status=lambda: {"state": "idle"})
    srv.start()
    yield srv, port, pressed
    srv.stop()


# ---------- settings and safety checks ----------

def test_off_by_default(tmp_path):
    from stella.config import load_config
    cfg = load_config(ROOT / "config.yaml", local=tmp_path / "none.yaml")
    assert cfg["remote"]["enabled"] is False and cfg["remote"]["token"] == ""
    assert remote_settings(cfg) is None


def test_token_from_config_or_env(monkeypatch):
    monkeypatch.delenv("STELLA_REMOTE_TOKEN", raising=False)
    s = remote_settings({"remote": {"enabled": True, "token": "abc"}})
    assert s == {"host": "127.0.0.1", "port": 8770, "token": "abc"}
    monkeypatch.setenv("STELLA_REMOTE_TOKEN", "from-env")
    assert remote_settings({"remote": {"enabled": True}})["token"] == "from-env"


def test_tokens_are_random_and_long():
    a, b = make_token(), make_token()
    assert a != b and len(a) >= 40


def test_token_script_prints_a_fresh_token(capsys):
    import remote_token
    assert remote_token.main() == 0
    out = capsys.readouterr().out
    assert "remote:" in out and "STELLA_TOKEN" in out


@pytest.mark.parametrize("ip, ok", [
    ("127.0.0.1", True), ("192.168.1.23", True), ("10.0.0.7", True), ("172.20.1.1", True),
    ("169.254.3.4", True), ("::1", True), ("fe80::1", True), ("::ffff:192.168.0.5", True),
    ("8.8.8.8", False), ("172.32.0.1", False), ("100.101.102.103", False), ("2001:4860::8888", False),
    ("not an ip", False),
])
def test_lan_only(ip, ok):
    assert is_lan(ip) is ok


def test_refuses_to_start_without_a_real_token():
    for token in ("", "short", "x" * 19):
        with pytest.raises(RemoteError, match="remote_token.py"):
            RemoteServer({"token": token}, lambda a: None)


def test_refuses_a_public_bind_address():
    with pytest.raises(RemoteError, match="LAN only"):
        RemoteServer({"host": "203.0.113.5", "token": TOKEN}, lambda a: None)
    assert RemoteServer({"host": "0.0.0.0", "token": TOKEN}, lambda a: None).url.startswith("http://127.0.0.1")


# ---------- the endpoint ----------

def test_presses_need_the_token(server):
    srv, port, pressed = server
    assert call(port, "/remote/wake", token=None)[0] == 401
    assert call(port, "/remote/wake", token="wrong" * 6)[0] == 401
    assert pressed == []
    code, body = call(port, "/remote/wake")
    assert code == 200 and body == {"ok": True, "action": "wake", "state": "idle"}
    assert call(port, "/remote/stop", header="X-Stella-Token")[0] == 200
    assert pressed == ["wake", "stop"]


def test_every_action_and_status(server):
    srv, port, pressed = server
    for action in ("wake", "talk", "release", "stop"):
        assert call(port, f"/remote/{action}")[0] == 200
    assert pressed == ["wake", "talk", "release", "stop"]
    code, body = call(port, "/remote/status", method="GET")
    assert code == 200 and body["state"] == "idle"
    assert call(port, "/remote/shutdown")[0] == 404              # only the four button presses exist
    assert call(port, "/api/send")[0] == 404
    assert call(port, "/remote/status", method="GET", token=None)[0] == 401


def test_wrong_tokens_lock_that_address_out(server):
    srv, port, pressed = server
    for _ in range(remote.MAX_FAILS):
        assert call(port, "/remote/wake", token="nope" * 6)[0] == 401
    assert call(port, "/remote/wake")[0] == 429                  # even the right token, for a minute
    assert pressed == []
    srv._fails.clear()                                           # (the minute passes)
    assert call(port, "/remote/wake")[0] == 200


def test_addresses_outside_the_lan_are_refused(server, monkeypatch):
    srv, port, pressed = server
    monkeypatch.setattr(remote, "is_lan", lambda ip: False)
    assert call(port, "/remote/wake")[0] == 403
    assert pressed == []


def test_a_broken_press_doesnt_take_the_server_down():
    port = free_port()

    def boom(action):
        raise RuntimeError("nope")

    srv = RemoteServer({"port": port, "token": TOKEN}, boom)
    srv.start()
    try:
        assert call(port, "/remote/wake")[0] == 500
        assert call(port, "/remote/status", method="GET")[0] == 200
    finally:
        srv.stop()


# ---------- hold-to-talk in the listener ----------

def test_hold_waits_out_pauses_until_release():
    loud = [__import__("numpy").full(512, 0.3, dtype="float32")]
    quiet = [__import__("numpy").zeros(512, dtype="float32")]

    def frames(seconds, f):
        return f * int(round(seconds / FRAME_SECONDS))

    q = queue.Queue()
    lis = Listener(q, EnergyVAD(0.01), None, silence_seconds=0.6)
    lis.capture(timeout=10)
    lis.hold(True)
    for f in frames(0.8, loud) + frames(1.5, quiet) + frames(0.8, loud) + frames(0.5, quiet):
        lis.process(f)
    assert q.empty()                         # a 1.5 s pause didn't end it while held
    assert lis.finish()                      # let go: send it now
    kind, audio = q.get_nowait()
    assert kind == "command" and len(audio) / 16000 > 3.0
    lis.hold(False)
    assert lis.seg.silence_seconds == 0.6    # back to normal


# ---------- what each press does in the hands-free loop ----------

class FakeSpeaker:
    def __init__(self):
        self.said, self.chimes, self.cut = [], [], 0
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

    def hold(self, on):
        self.calls.append(("hold", on))

    def finish(self):
        self.calls.append(("finish",))       # the real one hands over what he said as a "command"
        return True


class BlockingStdin:
    def __iter__(self):
        threading.Event().wait()
        return iter(())


def test_remote_presses_in_the_hands_free_loop(monkeypatch):
    monkeypatch.setattr(listener_mod, "Listener", FakeListener)
    monkeypatch.setattr(vad_mod, "load_vad", lambda: vad_mod.EnergyVAD())
    monkeypatch.setattr(sys, "stdin", BlockingStdin())
    cfg = {"assistant": {"name": "Stella"}, "debug": {"show_timings": False}, "tts": {"fast_start": True},
           "audio": {"silence_seconds": 0.6}, "vad": {"threshold": 0.5},
           "wake": {"mode": "name", "follow_up_seconds": 6, "sounds": True, "barge_in": "off"}}
    speaker, brain = FakeSpeaker(), FakeBrain()
    st = core.Stella(cfg, brain, speaker)
    settled = []
    st.settle_cut = settled.append
    st.cut_info = {"user": "long story", "heard": "Okay so", "unspoken": ["the rest"], "tools": [], "how": "remote"}

    t = threading.Thread(target=modes.run_hands_free, args=(st, FakeSTT(), None), daemon=True)
    t.start()
    while FakeListener.instance is None:
        pass
    lis = FakeListener.instance
    ev = lis.events

    ev.put(("remote", "wake"))                     # click: chime and listen
    ev.put(("command", "tell me a joke"))
    ev.put(("remote", "talk"))                     # hold: listen, pauses don't end it
    ev.put(("remote", "release"))                  # let go: send it now
    ev.put(("command", "what's the weather"))      # (what the listener hands over when it's let go)
    ev.put(("remote", "stop"))                     # double-click: back to waiting
    ev.put(("typed", "goodbye"))
    t.join(timeout=5)
    assert not t.is_alive()

    assert brain.heard == ["tell me a joke", "what's the weather"]
    assert speaker.chimes[:2] == ["wake", "wake"] and "sleep" in speaker.chimes
    calls = lis.calls
    assert calls.count(("capture", modes.REMOTE_LISTEN_SECONDS)) == 2
    talk = calls.index(("hold", True))
    assert calls[talk + 1] == ("capture", modes.REMOTE_LISTEN_SECONDS)
    assert ("finish",) in calls[talk:] and ("hold", False) in calls[talk:]
    stop_at = len(calls) - 1 - calls[::-1].index(("idle",))
    assert stop_at > talk
    assert [c["heard"] for c in settled] == ["Okay so"]   # a reply the button cut off is logged as said


def test_remote_press_mid_reply_cuts_her_off_and_keeps_what_she_said(monkeypatch):
    cfg = {"assistant": {"name": "Stella"}, "debug": {"show_timings": False}, "tts": {"fast_start": True},
           "audio": {}, "wake": {}}

    class CutSpeaker(FakeSpeaker):
        def interrupt(self):
            self.cut += 1
            return "Sure, so the", ["rest of it."]

    st = core.Stella(cfg, FakeBrain(), CutSpeaker())
    st.interrupt("remote")                         # not mid-reply: nothing happens
    assert st.cut_info is None
    st._responding = True
    st.interrupt("remote")                         # mid-reply: she stops now
    assert st.speaker.cut == 1 and st.cut_info["heard"] == "Sure, so the" and st.cut_info["how"] == "remote"


def test_junk_content_length_doesnt_hang_or_crash(server):
    """A negative or non-numeric Content-Length used to read until the socket closed, or crash the handler."""
    srv, port, pressed = server
    for bad in (b"-5", b"abc"):
        s = socket.create_connection(("127.0.0.1", port), timeout=3)
        s.sendall(b"POST /remote/wake HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + TOKEN.encode()
                  + b"\r\nContent-Length: " + bad + b"\r\n\r\n")
        reply = s.recv(4096)
        s.close()
        assert reply.startswith(b"HTTP/1.")
    assert call(port, "/remote/wake")[0] == 200           # still answering normally
