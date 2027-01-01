"""The app standard (stella/standard.py): GET /api/ping and POST /api/quit on her page's server, the
--engine mode's console rules, and the engine key staying out of logs. Real HTTP on 127.0.0.1; phones and
strangers are played with WebServer.client_ip, like test_phone.py."""

import http.client
import json
import queue
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stella import busy, standard  # noqa: E402
from stella import __version__  # noqa: E402
from stella.modes import leave, read_stdin  # noqa: E402
from stella.web import COOKIE, Bus, WebServer, cookie_value  # noqa: E402

KEY = "engine-key-" + "z" * 32
PHONE_KEY = "p" * 43
PHONE = "100.101.102.103"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def make(cfg=None, token=KEY, **kw):
    bus, inbox, lines = Bus(), queue.Queue(), []
    web = WebServer({"port": free_port(), **(cfg or {})}, bus, inbox, hello=lambda: {"name": "Stella"},
                    timers=lambda: [], log=lines.append, engine_token=token, **kw)
    web.client_ip = lambda h: h.headers.get("X-Test-IP") or h.client_address[0]
    quits = []
    web.on_quit = lambda: quits.append(time.monotonic())
    web.start()
    return web, bus, lines, quits


@pytest.fixture
def server():
    web, bus, lines, quits = make()
    yield web, bus, lines, quits
    web.stop()


def request(web, method, path, ip=None, headers=None, host=None):
    conn = http.client.HTTPConnection("127.0.0.1", web.port, timeout=3)
    h = {"Host": host or f"127.0.0.1:{web.port}", **(headers or {})}
    if ip:
        h["X-Test-IP"] = ip
    conn.request(method, path, body=b"" if method == "POST" else None, headers=h)
    r = conn.getresponse()
    status, body = r.status, r.read()
    conn.close()
    try:
        return status, json.loads(body)
    except ValueError:
        return status, body


# ---------------------------------------------------------------------- ping

def test_ping_shape(server):
    web, _, _, _ = server
    status, body = request(web, "GET", "/api/ping")
    assert status == 200
    assert body == {"app": "stella", "version": __version__, "mode": "browser", "busy": False}
    assert set(body) == {"app", "version", "mode", "busy"}
    assert isinstance(body["version"], str) and body["version"] == standard.VERSION


def test_ping_needs_no_header_or_cookie_from_this_pc(server):
    web, _, _, _ = server
    conn = http.client.HTTPConnection("127.0.0.1", web.port, timeout=3)
    conn.request("GET", "/api/ping")      # nothing but what http.client adds (Host)
    r = conn.getresponse()
    assert r.status == 200 and json.loads(r.read())["app"] == "stella"
    conn.close()


def test_ping_is_fast_even_while_she_is_busy(server):
    web, bus, _, _ = server
    web.busy = lambda: time.sleep(0) or True           # in-memory check only
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        status, body = request(web, "GET", "/api/ping")
        times.append(time.perf_counter() - t0)
        assert status == 200 and body["busy"] is True
    assert max(times) < 0.5, times                     # the standard says within 1 second; this is far under


def test_ping_reports_each_mode(server):
    web, _, _, _ = server
    for mode in ("engine", "window", "browser"):
        web.mode = mode
        assert request(web, "GET", "/api/ping")[1]["mode"] == mode
    web.mode = "something else"
    assert request(web, "GET", "/api/ping")[1]["mode"] == "browser"    # never an unknown mode


def test_busy_follows_her_state_and_saving(server):
    from stella.core import Stella
    web, bus, _, _ = server

    class Half:                  # just what Stella.busy() reads
        _responding = False
        BUSY_STATES = Stella.BUSY_STATES
    me = Half()
    me.bus = bus
    web.busy = lambda: Stella.busy(me)
    for state, expect in (("idle", False), ("listening", False), ("hearing", True),
                          ("thinking", True), ("speaking", True), ("ready", False)):
        bus.emit("state", state=state)
        assert request(web, "GET", "/api/ping")[1]["busy"] is expect, state
    me._responding = True
    assert request(web, "GET", "/api/ping")[1]["busy"] is True
    me._responding = False
    with busy.saving():
        assert request(web, "GET", "/api/ping")[1]["busy"] is True
    assert request(web, "GET", "/api/ping")[1]["busy"] is False


def test_a_broken_busy_check_never_breaks_the_ping(server):
    web, _, _, _ = server
    web.busy = lambda: 1 / 0
    assert request(web, "GET", "/api/ping") == (200, {"app": "stella", "version": __version__,
                                                      "mode": "browser", "busy": False})


def test_saving_marks_real_writes(tmp_path, monkeypatch):
    """Chats, the conversation log, facts and settings.json count as saving while they're written."""
    import os
    from stella import chats, memory, models
    seen = []
    real_replace = os.replace

    def spy(a, b):
        seen.append(busy.active())
        return real_replace(a, b)
    monkeypatch.setattr(chats.os, "replace", spy)
    store = chats.ChatStore(tmp_path / "chats")
    chat = store.create("hi")
    store.add(chat["id"], "user", "hello")
    facts = memory.FactStore(tmp_path / "facts.md")
    facts.add("lifts on Mondays")
    models.update_settings(tmp_path, brain="qwen3:8b")
    assert seen and all(seen)
    assert not busy.active()
    flags = []
    busy.marks_saving(lambda: flags.append(busy.active()))()
    assert flags == [True] and not busy.active()


def test_ping_for_phones_and_strangers():
    web, _, lines, _ = make({"phone_access": True, "phone_token": PHONE_KEY})
    try:
        host = f"stella-pc:{web.port}"
        cookie = {"Cookie": f"{COOKIE}={cookie_value(PHONE_KEY)}"}
        assert request(web, "GET", "/api/ping", ip=PHONE, host=host, headers=cookie)[0] == 200   # paired phone
        assert request(web, "GET", "/api/ping", ip=PHONE, host=host)[0] == 401                  # not paired yet
        assert request(web, "GET", "/api/ping", ip="192.168.1.20", host=host)[0] == 403        # the Wi-Fi
        assert request(web, "GET", "/api/ping", ip="8.8.8.8", host=host, headers=cookie)[0] == 403
    finally:
        web.stop()


def test_ping_refused_for_another_sites_address(server):
    web, _, _, _ = server
    assert request(web, "GET", "/api/ping", host="evil.example")[0] == 403     # DNS rebinding


# ---------------------------------------------------------------------- quit

def test_quit_with_the_right_key(server):
    web, _, lines, quits = server
    t0 = time.monotonic()
    assert request(web, "POST", "/api/quit", headers={"X-Stella-Engine": KEY}) == (200, {"ok": True})
    deadline = time.monotonic() + 3
    while not quits and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(quits) == 1 and quits[0] >= t0
    assert not any(KEY in line for line in lines)


def test_quit_refuses_a_wrong_or_missing_key(server):
    web, _, lines, quits = server
    assert request(web, "POST", "/api/quit")[0] == 403
    assert request(web, "POST", "/api/quit", headers={"X-Stella-Engine": ""})[0] == 403
    assert request(web, "POST", "/api/quit", headers={"X-Stella-Engine": KEY + "x"})[0] == 403
    assert request(web, "POST", "/api/quit", headers={"X-Stella-Engine": KEY[:-1]})[0] == 403
    assert request(web, "POST", "/api/quit", headers={"X-Stella": "1", "X-Stella-Engine": "nope"})[0] == 403
    assert request(web, "GET", "/api/quit", headers={"X-Stella-Engine": KEY})[0] == 404    # POST only
    time.sleep(0.1)
    assert quits == []
    assert any("refused a request to quit" in line for line in lines)
    assert not any(KEY in line for line in lines)


def test_quit_is_always_refused_with_no_key_set(monkeypatch):
    monkeypatch.delenv(standard.TOKEN_ENV, raising=False)
    for token in (None, ""):          # None: read the (missing) environment variable
        web, _, lines, quits = make(token=token)
        try:
            assert request(web, "POST", "/api/quit", headers={"X-Stella-Engine": ""})[0] == 403
            assert request(web, "POST", "/api/quit", headers={"X-Stella-Engine": "anything"})[0] == 403
            assert request(web, "POST", "/api/quit")[0] == 403
            time.sleep(0.05)
            assert quits == []
            assert any("no engine key set" in line for line in lines)
        finally:
            web.stop()


def test_quit_reads_the_environment_by_default(monkeypatch):
    monkeypatch.setenv(standard.TOKEN_ENV, KEY)
    web, _, _, quits = make(token=None)
    try:
        assert request(web, "POST", "/api/quit", headers={"X-Stella-Engine": KEY})[0] == 200
    finally:
        web.stop()


def test_quit_never_from_a_phone_even_with_the_key():
    web, _, lines, quits = make({"phone_access": True, "phone_token": PHONE_KEY})
    try:
        host = f"stella-pc:{web.port}"
        h = {"X-Stella-Engine": KEY, "Cookie": f"{COOKIE}={cookie_value(PHONE_KEY)}",
             "Origin": f"http://{host}", "X-Stella": "1"}
        assert request(web, "POST", "/api/quit", ip=PHONE, host=host, headers=h)[0] == 403
        assert request(web, "POST", "/api/quit", ip="192.168.1.20", host=host, headers=h)[0] == 403
        time.sleep(0.05)
        assert quits == [] and not any(KEY in line for line in lines)
    finally:
        web.stop()


def test_quit_answers_before_it_closes(server):
    """The answer goes out first, then the quit runs (on its own thread), so the caller always hears ok."""
    web, _, _, _ = server
    started = threading.Event()
    web.on_quit = lambda: (started.set(), time.sleep(0.5))
    t0 = time.perf_counter()
    assert request(web, "POST", "/api/quit", headers={"X-Stella-Engine": KEY})[0] == 200
    assert time.perf_counter() - t0 < 0.4
    assert started.wait(2)


def test_quit_failure_is_logged_not_raised(server):
    web, _, lines, _ = server
    web.on_quit = lambda: 1 / 0
    assert request(web, "POST", "/api/quit", headers={"X-Stella-Engine": KEY})[0] == 200
    deadline = time.monotonic() + 2
    while not any("quit failed" in line for line in lines) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert any("quit failed" in line for line in lines)


def test_quit_without_a_handler_says_so(server):
    web, _, _, _ = server
    web.on_quit = None
    assert request(web, "POST", "/api/quit", headers={"X-Stella-Engine": KEY})[0] == 503


# ---------------------------------------------------------------------- the key itself

def test_token_check():
    assert standard.token_ok(KEY, KEY)
    assert not standard.token_ok(KEY, KEY.upper())
    assert not standard.token_ok("", "")
    assert not standard.token_ok("", KEY)
    assert not standard.token_ok(None, KEY)
    assert not standard.token_ok(KEY, None)
    assert not standard.token_ok(KEY, "")


def test_key_is_taken_out_of_the_environment():
    env = {standard.TOKEN_ENV: f"  {KEY} \n", "OTHER": "x"}
    assert standard.take_engine_token(env) == KEY
    assert standard.TOKEN_ENV not in env and env == {"OTHER": "x"}
    assert standard.take_engine_token({}) == ""


def test_key_never_in_the_log_file(tmp_path, monkeypatch, capsys):
    """Engine mode's log file gets everything she prints; nothing she prints holds the key."""
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    path = standard.log_to_file(tmp_path / "logs")
    web, _, lines, _ = make()
    web.log = print
    try:
        request(web, "POST", "/api/quit", headers={"X-Stella-Engine": "wrong"})
        request(web, "POST", "/api/quit", headers={"X-Stella-Engine": KEY})
        time.sleep(0.1)
        sys.stdout.flush()
    finally:
        web.stop()
    text = path.read_text(encoding="utf-8")
    assert "refused a request to quit (wrong key)" in text and "saving and closing" in text
    assert KEY not in text and KEY not in capsys.readouterr().out


def test_log_file_keeps_the_last_run(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    first = standard.log_to_file(tmp_path)
    print("first run")
    sys.stdout.flush()
    done = sys.stdout.streams[-1]
    monkeypatch.setattr(sys, "stdout", sys.__stdout__)
    monkeypatch.setattr(sys, "stderr", sys.__stderr__)
    done.close()  # the first run is over: Windows won't rename a file that's still open
    second = standard.log_to_file(tmp_path)
    print("second run")
    sys.stdout.flush()
    assert first == second
    assert "second run" in second.read_text(encoding="utf-8")
    assert "first run" in (tmp_path / "stella.previous.log").read_text(encoding="utf-8")


def test_running_finds_her_and_only_her(server):
    web, _, _, _ = server
    assert standard.running(web.port)["app"] == "stella"
    assert standard.running(free_port(), timeout=0.3) is None


def test_default_port_is_8766_and_config_wins(tmp_path):
    assert standard.DEFAULT_PORT == 8766
    import yaml
    assert yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["web"]["port"] == 8766
    cfg = tmp_path / "config.yaml"
    cfg.write_text("web:\n  port: 8766\n")
    assert standard.configured_port(str(cfg)) == 8766
    (tmp_path / "config.local.yaml").write_text("web:\n  port: 9001\n")
    assert standard.configured_port(str(cfg)) == 9001
    assert standard.configured_port(str(tmp_path / "missing.yaml")) == 8766


# ---------------------------------------------------------------------- engine mode: no console

class FakeStella:
    def __init__(self, console=True):
        self.console = console
        self.cut_info = None
        self.states, self.lines = [], []
        self.exit_reason = "quit"

    def state(self, s, **_):
        self.states.append(s)

    def shutdown_line(self, line=None):
        self.lines.append(line or "bye")


def test_engine_mode_never_reads_the_console(monkeypatch):
    """With no console, stdin is empty or closed: reading it would say "eof" and close her."""
    import io
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    events = queue.Queue()
    read_stdin(events, FakeStella(console=False))
    time.sleep(0.1)
    assert events.empty()
    read_stdin(events, FakeStella(console=True))
    assert events.get(timeout=2) == ("eof", None)


def test_quit_from_the_engine_key_is_quiet():
    st = FakeStella(console=False)
    leave(st, "engine")
    assert st.lines == [] and st.states == ["offline"] and st.exit_reason == "quit"
    st = FakeStella()
    leave(st, "quit")
    assert st.lines == ["bye"]                      # the tray's Quit still says goodbye out loud
    st = FakeStella()
    leave(st, "restart")
    assert st.exit_reason == "restart"


def test_main_knows_the_new_flags():
    import subprocess
    out = subprocess.run([sys.executable, str(ROOT / "main.py"), "--help"], capture_output=True, text=True,
                         cwd=str(ROOT), timeout=120)
    assert out.returncode == 0, out.stderr
    for flag in ("--engine", "--no-update", "--window", "--browser", "--no-browser"):
        assert flag in out.stdout
