"""Phone access over Tailscale: her page answers this PC with no key, Tailscale devices with the key
(then a cookie), and nobody else. Real HTTP on 127.0.0.1; the caller's address is swapped in through
WebServer.client_ip so a test can play a phone (100.x) or a stranger on the Wi-Fi."""

import http.client
import json
import queue
import socket
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stella import web as webmod  # noqa: E402
from stella.web import (COOKIE, Bus, WebServer, cookie_value, is_loopback, is_tailscale,  # noqa: E402
                        phone_addresses, phone_settings, tailscale_names)

TOKEN = "k" * 43
PHONE = "100.101.102.103"
PHONE_HOST = "stella-pc"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def make(cfg):
    bus, inbox, lines = Bus(), queue.Queue(), []
    web = WebServer({"port": free_port(), **cfg}, bus, inbox,
                    hello=lambda: {"name": "Stella", "user": "Sam"},
                    timers=lambda: [{"id": 1, "name": "pizza timer", "seconds": 60, "ends_at": time.time() + 60}],
                    log=lines.append)
    # Tests can't send from a real 100.x address, so they say who they are with a test-only header.
    web.client_ip = lambda h: h.headers.get("X-Test-IP") or h.client_address[0]
    web.start()
    return web, inbox, lines


@pytest.fixture
def phone_on():
    web, inbox, lines = make({"phone_access": True, "phone_token": TOKEN})
    yield web, inbox, lines
    web.stop()


@pytest.fixture
def phone_off():
    web, inbox, lines = make({})
    yield web, inbox, lines
    web.stop()


def request(web, method, path, ip=None, host=None, headers=None, body=None):
    """One request, no redirects followed. Returns (status, headers, body)."""
    conn = http.client.HTTPConnection("127.0.0.1", web.port, timeout=3)
    h = {"Host": host or f"127.0.0.1:{web.port}", **(headers or {})}
    if ip:
        h["X-Test-IP"] = ip
    data = json.dumps(body).encode() if body is not None else None
    if data is not None:
        h["Content-Type"] = "application/json"
    conn.request(method, path, body=data, headers=h)
    r = conn.getresponse()
    out = (r.status, {k.lower(): v for k, v in r.getheaders()}, r.read())
    conn.close()
    return out


def phone(web, method, path, cookie=True, origin=True, headers=None, body=None, ip=PHONE):
    """A request from the paired phone, as its browser would send it."""
    host = f"{PHONE_HOST}:{web.port}"
    h = dict(headers or {})
    if cookie:
        h["Cookie"] = f"{COOKIE}={cookie_value(TOKEN)}"
    if origin and method == "POST":
        h.setdefault("Origin", f"http://{host}")
    if method == "POST":
        h.setdefault("X-Stella", "1")
    return request(web, method, path, ip=ip, host=host, headers=h, body=body)


def first_event(web, headers, host, ip=None):
    """The hello event from /events."""
    conn = http.client.HTTPConnection("127.0.0.1", web.port, timeout=3)
    conn.request("GET", "/events", headers={"Host": host, **headers, **({"X-Test-IP": ip} if ip else {})})
    r = conn.getresponse()
    assert r.status == 200
    while True:
        line = r.fp.readline().decode().strip()
        if line.startswith("data: "):
            conn.close()
            return json.loads(line[6:])


# ---------- addresses and settings ----------

@pytest.mark.parametrize("ip, ok", [
    ("100.64.0.1", True), ("100.101.102.103", True), ("100.127.255.254", True),
    ("::ffff:100.100.1.1", True), ("fd7a:115c:a1e0::1", True), ("fd7a:115c:a1e0:ab12::53", True),
    ("100.63.255.255", False), ("100.128.0.1", False), ("192.168.1.20", False), ("10.0.0.5", False),
    ("127.0.0.1", False), ("8.8.8.8", False), ("fd7a:115c:a1e1::1", False), ("fe80::1", False), ("nope", False),
])
def test_tailscale_range(ip, ok):
    assert is_tailscale(ip) is ok


def test_loopback():
    assert is_loopback("127.0.0.1") and is_loopback("::1") and is_loopback("::ffff:127.0.0.1")
    assert not is_loopback("192.168.1.2") and not is_loopback("100.64.0.1") and not is_loopback("x")


def test_off_by_default(tmp_path):
    from stella.config import load_config
    cfg = load_config(ROOT / "config.yaml", local=tmp_path / "none.yaml")
    assert cfg["web"]["phone_access"] is False and cfg["web"]["phone_token"] == ""
    assert cfg["web"]["host"] == "127.0.0.1"
    assert phone_settings(cfg["web"]) is None


def test_key_from_config_or_env(monkeypatch):
    monkeypatch.delenv("STELLA_PHONE_TOKEN", raising=False)
    assert phone_settings({"phone_access": True, "phone_token": TOKEN}) == {"token": TOKEN}
    monkeypatch.setenv("STELLA_PHONE_TOKEN", "e" * 30)
    assert phone_settings({"phone_access": True})["token"] == "e" * 30


def test_wont_turn_on_without_a_real_key(monkeypatch):
    monkeypatch.delenv("STELLA_PHONE_TOKEN", raising=False)
    for token in ("", "short", "x" * 19):
        web, _, _ = make({"phone_access": True, "phone_token": token})
        try:
            assert not web.phone_on and "phone_token.py" in web.phone_error
            assert web.host == "127.0.0.1"                       # stays this-PC-only
            assert request(web, "GET", f"/?key={token}", ip=PHONE)[0] == 403
            assert request(web, "GET", "/")[0] == 200
        finally:
            web.stop()


def test_cookie_is_not_the_key():
    assert TOKEN not in cookie_value(TOKEN) and cookie_value(TOKEN) != cookie_value(TOKEN + "x")


# ---------- this PC ----------

def test_this_pc_needs_no_key(phone_on):
    web, inbox, _ = phone_on
    assert web.host in ("::", "0.0.0.0")                          # reachable from Tailscale now
    status, _, body = request(web, "GET", "/")
    assert status == 200 and b"<title>Stella</title>" in body
    assert request(web, "GET", "/api/timers")[0] == 200
    status, _, body = request(web, "POST", "/api/send", headers={"X-Stella": "1"}, body={"text": "hi"})
    assert status == 200 and inbox.get_nowait() == ("web", "hi")
    assert request(web, "POST", "/api/listen", headers={"X-Stella": "1"}, body={})[0] == 200
    assert inbox.get_nowait() == ("listen", None)
    hello = first_event(web, {}, f"127.0.0.1:{web.port}")
    assert hello["type"] == "hello" and hello["remote"] is False


def test_this_pc_still_blocks_other_sites(phone_on):
    web, inbox, _ = phone_on
    assert request(web, "POST", "/api/send", body={"text": "hi"})[0] == 403                # no X-Stella
    assert request(web, "POST", "/api/send", headers={"X-Stella": "1", "Origin": "https://evil.example"},
                   body={"text": "hi"})[0] == 403
    assert inbox.empty()


def test_dns_rebinding_is_refused(phone_off):
    web, inbox, lines = phone_off
    assert request(web, "GET", "/", host=f"evil.example:{web.port}")[0] == 403
    assert request(web, "GET", "/events", host=f"evil.example:{web.port}")[0] == 403
    assert request(web, "GET", "/", host=f"localhost:{web.port}")[0] == 200
    assert request(web, "GET", "/", host=f"[::1]:{web.port}")[0] == 200
    assert any("rebinding" in line for line in lines)


def test_proxied_requests_are_refused(phone_on):
    web, _, _ = phone_on
    for header in ("X-Forwarded-For", "Tailscale-User-Login", "Forwarded"):
        assert request(web, "GET", "/", headers={header: "100.100.1.1"})[0] == 403
    assert phone(web, "GET", "/", headers={"X-Forwarded-For": "1.2.3.4"})[0] == 403


# ---------- a phone on Tailscale ----------

def test_unpaired_phone_is_refused(phone_on):
    web, inbox, _ = phone_on
    for path in ("/", "/index.html", "/events", "/api/timers", "/nope"):
        status, _, body = phone(web, "GET", path, cookie=False)
        assert status == 401 and b"EventSource" not in body
    assert phone(web, "POST", "/api/send", cookie=False, body={"text": "hi"})[0] == 401
    assert inbox.empty()


def test_pairing_sets_the_cookie_and_cleans_the_address(phone_on):
    web, _, lines = phone_on
    status, headers, _ = phone(web, "GET", f"/?key={TOKEN}", cookie=False)
    assert status == 303 and headers["location"] == "/"
    cookie = headers["set-cookie"]
    assert cookie.startswith(f"{COOKIE}={cookie_value(TOKEN)};")
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and "Path=/" in cookie
    assert TOKEN not in cookie
    assert any("paired a phone" in line for line in lines)
    # the key on any page goes back to the clean page, never to a made-up place
    assert phone(web, "GET", f"//evil.example/?key={TOKEN}", cookie=False)[1]["location"] == "/"


def test_paired_phone_can_read_and_type(phone_on):
    web, inbox, _ = phone_on
    status, headers, body = phone(web, "GET", "/")
    assert status == 200 and b"EventSource" in body and headers["referrer-policy"] == "no-referrer"
    assert json.loads(phone(web, "GET", "/api/timers")[2])[0]["name"] == "pizza timer"
    hello = first_event(web, {"Cookie": f"{COOKIE}={cookie_value(TOKEN)}"}, f"{PHONE_HOST}:{web.port}", ip=PHONE)
    assert hello["type"] == "hello" and hello["remote"] is True and hello["user"] == "Sam"
    assert phone(web, "POST", "/api/send", body={"text": "  hi from my phone "})[0] == 200
    assert inbox.get_nowait() == ("web", "hi from my phone")


def test_tailscale_ipv6_phone_works(phone_on):
    web, inbox, _ = phone_on
    assert phone(web, "GET", "/", ip="fd7a:115c:a1e0::42")[0] == 200
    assert phone(web, "GET", "/", ip="fd7a:115c:a1e0::42", cookie=False)[0] == 401


def test_phone_cant_press_the_pc_mic(phone_on):
    web, inbox, _ = phone_on
    assert phone(web, "POST", "/api/listen", body={})[0] == 403
    assert inbox.empty()


def test_phone_posts_need_a_matching_origin(phone_on):
    web, inbox, _ = phone_on
    assert phone(web, "POST", "/api/send", origin=False, body={"text": "a"})[0] == 403            # none at all
    for bad in ("https://evil.example", "null", f"http://{PHONE_HOST}:1", "http://100.64.0.9:8765"):
        assert phone(web, "POST", "/api/send", headers={"Origin": bad}, body={"text": "b"})[0] == 403
    assert phone(web, "POST", "/api/send", headers={"X-Stella": "0"}, body={"text": "c"})[0] == 403
    assert inbox.empty()
    referer = f"http://{PHONE_HOST}:{web.port}/"                                              # no Origin: Referer counts
    assert phone(web, "POST", "/api/send", origin=False, headers={"Referer": referer}, body={"text": "d"})[0] == 200
    assert inbox.get_nowait() == ("web", "d")


def test_wrong_key_is_refused_then_locked_out(phone_on):
    web, _, lines = phone_on
    for _ in range(5):
        status, headers, _ = phone(web, "GET", "/?key=" + "w" * 43, cookie=False)
        assert status == 401 and "set-cookie" not in headers
    assert phone(web, "GET", f"/?key={TOKEN}", cookie=False)[0] == 429           # even the right key, for a minute
    assert phone(web, "GET", "/", cookie=False)[0] == 401
    assert phone(web, "GET", f"/?key={TOKEN}", cookie=False, ip="100.64.0.2")[0] == 303   # other devices unaffected
    assert sum("wrong phone key" in line for line in lines) == 1                 # logged once per address


def test_wrong_cookie_is_refused(phone_on):
    web, _, _ = phone_on
    for bad in (f"{COOKIE}=nope", f"{COOKIE}={cookie_value('other-key-' * 3)}", "junk=;;;\"", f"{COOKIE}={TOKEN}"):
        assert phone(web, "GET", "/", cookie=False, headers={"Cookie": bad})[0] == 401


# ---------- everyone else ----------

@pytest.mark.parametrize("ip", ["192.168.1.50", "10.0.0.7", "8.8.8.8", "2001:4860::8888", "fe80::1"])
def test_lan_and_internet_are_refused_even_with_the_key(phone_on, ip):
    web, inbox, _ = phone_on
    status, headers, _ = phone(web, "GET", f"/?key={TOKEN}", cookie=False, ip=ip)
    assert status == 403 and "set-cookie" not in headers
    assert phone(web, "GET", "/", ip=ip)[0] == 403                               # a stolen cookie doesn't help
    assert phone(web, "GET", "/events", ip=ip)[0] == 403
    assert phone(web, "POST", "/api/send", ip=ip, body={"text": "hi"})[0] == 403
    assert inbox.empty()


def test_feature_off_means_only_this_pc(phone_off):
    web, inbox, _ = phone_off
    assert web.host == "127.0.0.1" and not web.phone_on
    assert request(web, "GET", "/")[0] == 200
    for ip in (PHONE, "192.168.1.50"):
        assert request(web, "GET", f"/?key={TOKEN}", ip=ip)[0] == 403
        assert request(web, "GET", "/", ip=ip, headers={"Cookie": f"{COOKIE}={cookie_value(TOKEN)}"})[0] == 403
        assert request(web, "POST", "/api/send", ip=ip, headers={"X-Stella": "1"}, body={"text": "x"})[0] == 403
    assert inbox.empty()


def test_refusals_are_logged_once_per_address(phone_on):
    web, _, lines = phone_on
    for _ in range(4):
        phone(web, "GET", "/", ip="192.168.1.50")
    phone(web, "GET", "/", ip="192.168.1.51")
    refused = [line for line in lines if "refused a visit" in line]
    assert len(refused) == 2 and "192.168.1.50" in refused[0] and "192.168.1.51" in refused[1]


def test_the_key_never_reaches_the_log(phone_on, capsys):
    web, _, lines = phone_on
    phone(web, "GET", f"/?key={TOKEN}", cookie=False)                            # pairing
    phone(web, "GET", f"/?key={TOKEN}x", cookie=False, ip="100.64.0.3")          # near miss
    phone(web, "GET", f"/?key={TOKEN}", cookie=False, ip="192.168.1.9")          # wrong network
    phone(web, "GET", "/", cookie=False, ip="100.64.0.4")                        # unpaired
    phone(web, "GET", f"/?key={TOKEN}", ip="127.0.0.1", headers={"X-Forwarded-For": "1.1.1.1"})
    out = capsys.readouterr()
    assert lines, "expected some log lines"
    for text in [*lines, out.out, out.err]:
        assert TOKEN not in text and cookie_value(TOKEN) not in text


# ---------- boot line helpers and the key script ----------

def test_no_tailscale_app_means_no_names(monkeypatch, tmp_path):
    monkeypatch.setattr(webmod.shutil, "which", lambda name: None)
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    assert tailscale_names() == {}
    assert phone_addresses(8766, {}) == []


def test_tailscale_names_from_the_cli(monkeypatch):
    class Done:
        stdout = json.dumps({"Self": {"DNSName": "stella-pc.tail1234.ts.net.",
                                      "TailscaleIPs": ["100.90.1.2", "fd7a:115c:a1e0::9"]}})
    monkeypatch.setattr(webmod.shutil, "which", lambda name: "/usr/bin/tailscale")
    monkeypatch.setattr(webmod.subprocess, "run", lambda *a, **k: Done())
    names = tailscale_names()
    assert names == {"dns": "stella-pc.tail1234.ts.net", "short": "stella-pc",
                     "ips": ["100.90.1.2", "fd7a:115c:a1e0::9"]}
    assert phone_addresses(8766, names) == ["http://stella-pc:8766", "http://stella-pc.tail1234.ts.net:8766",
                                            "http://100.90.1.2:8766"]


def test_tailscale_cli_trouble_never_raises(monkeypatch):
    monkeypatch.setattr(webmod.shutil, "which", lambda name: "/usr/bin/tailscale")

    def boom(*a, **k):
        raise webmod.subprocess.TimeoutExpired("tailscale", 3)
    monkeypatch.setattr(webmod.subprocess, "run", boom)
    assert tailscale_names() == {}


def test_key_script_makes_a_fresh_key(capsys):
    import phone_token
    assert phone_token.main([]) == 0
    out = capsys.readouterr().out
    assert "phone_access: true" in out and "phone_token:" in out and "--link" in out


def test_key_script_prints_the_pairing_link(tmp_path, monkeypatch, capsys):
    import phone_token
    monkeypatch.delenv("STELLA_PHONE_TOKEN", raising=False)
    monkeypatch.setattr(phone_token, "phone_addresses", lambda port: [f"http://stella-pc:{port}"])
    cfg = tmp_path / "config.yaml"
    cfg.write_text("web:\n  enabled: true\n")           # no port of its own: her default, 8766
    (tmp_path / "config.local.yaml").write_text(f"web:\n  phone_access: true\n  phone_token: {TOKEN}\n")
    assert phone_token.main(["--link", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert f"http://stella-pc:8766/?key={TOKEN}" in out and "Heads up" not in out
    # his own web.port in config.local.yaml still wins
    (tmp_path / "config.local.yaml").write_text(f"web:\n  phone_access: true\n  phone_token: {TOKEN}\n  port: 9100\n")
    assert phone_token.main(["--link", "--config", str(cfg)]) == 0
    assert f"http://stella-pc:9100/?key={TOKEN}" in capsys.readouterr().out
    (tmp_path / "config.local.yaml").write_text("web:\n  phone_access: false\n")
    assert phone_token.main(["--link", "--config", str(cfg)]) == 1
    assert "phone_token.py" in capsys.readouterr().out
