"""Stella's web page: a local server so you can see and talk to her in your browser.

    http://127.0.0.1:8765      (only reachable from this computer by default)

How it works, no extra packages:
- GET  /           the page (stella/web/index.html)
- GET  /events     a live stream (Server-Sent Events) of everything Stella does: state changes,
                   your messages, her reply word by word, tool cards, timer alerts, audio levels
- POST /api/send   type a message (goes into the same queue as your voice)
- POST /api/listen like saying "Hey Stella": chime and listen
- GET  /api/timers running timers and upcoming alarms, for the countdowns
- POST /api/stop   the Stop button: she stops mid-reply (the same interrupt as talking over her)
- POST /api/regenerate   ask his last message again, replacing her last reply

Her chats (stella/chats.py), when memory.chats is on:
- GET  /api/chats              every chat, newest first, and which one is open
- GET  /api/chats/search?q=    chats that mention something, each with a snippet
- POST /api/chats/new | open | delete   {id}: queued for the main loop, so never mid-reply
- POST /api/chats/rename       {id, title}
- GET  /markdown.js            the page's safe markdown renderer (a static file)
Every route, old and new, goes through the same access check (_gate) and POSTs through the same
X-Stella header and Origin check.

Safety: it only listens on 127.0.0.1, and POSTs need a custom header plus a matching Origin,
so a random website you visit can't send commands to Stella through your browser. Requests for
this PC must also name it (Host 127.0.0.1 or localhost), which stops DNS rebinding tricks.

Phone access (off by default, web.phone_access): the page also listens on your other network
addresses so your phone can open it over Tailscale. Then:
- This PC still needs no key, exactly as before.
- Tailscale devices (100.64.0.0/10, fd7a:115c:a1e0::/48) need the phone key once: open
  http://<pc>:8765/?key=KEY, the server sets an HttpOnly, SameSite=Strict cookie and sends you
  to the clean address. Every route (page, event stream, timers, send) needs that cookie.
- Everyone else (your Wi-Fi, the internet, proxies like tailscale serve/funnel) gets a 403,
  even with the key. Each refused address is logged once. The key is never logged.
- POSTs from a phone also need an Origin (or Referer) that matches the address it opened, and
  the mic button is PC-only: the phone has no way to send its mic to her, so it types instead.
- Five wrong keys from one address lock it out for a minute. No key set: phone access stays off.
"""

from __future__ import annotations

import collections
import hashlib
import hmac
import ipaddress
import json
import os
import queue
import shutil
import socket
import subprocess
import threading
import time
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlsplit

from stella.remote import MIN_TOKEN

PAGE = Path(__file__).parent / "web" / "index.html"
STATIC = {"/markdown.js": (Path(__file__).parent / "web" / "markdown.js", "text/javascript; charset=utf-8")}
KEEP_EVENTS = {"user", "reply", "announce", "error"}  # replayed to a freshly opened page

# ---- phone access over Tailscale
TAILSCALE_NETS = [ipaddress.ip_network(n) for n in ("100.64.0.0/10", "fd7a:115c:a1e0::/48")]
LOCAL_NAMES = {"127.0.0.1", "localhost", "::1"}
PROXY_HEADERS = ("X-Forwarded-For", "X-Forwarded-Host", "Forwarded", "X-Real-IP",
                 "Tailscale-User-Login", "Tailscale-Funnel-Request")
COOKIE = "stella_phone"
COOKIE_DAYS = 365                      # make a new key to sign every phone out
MAX_FAILS, LOCKOUT_SECONDS = 5, 60.0   # wrong keys from one address, then a minute's wait


class WebText(str):
    """A message typed on her page. It's a plain string (so everything that reads the queue still works),
    plus how it was sent: "typed" on this PC, "phone" over Tailscale."""
    via = "typed"

    def __new__(cls, text: str, via: str = "typed"):
        obj = super().__new__(cls, text)
        obj.via = via
        return obj


class PhoneError(Exception):
    """Phone access can't turn on, explained in plain words."""


def _addr(ip: str):
    try:
        addr = ipaddress.ip_address(str(ip).split("%", 1)[0])
    except ValueError:
        return None
    if addr.version == 6 and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return addr


def is_loopback(ip: str) -> bool:
    """This computer talking to itself (127.x.x.x or ::1)."""
    addr = _addr(ip)
    return bool(addr and addr.is_loopback)


def is_tailscale(ip: str) -> bool:
    """A device on a Tailscale network (its 100.x.y.z or fd7a:115c:a1e0:: address)."""
    addr = _addr(ip)
    return bool(addr and any(addr in net for net in TAILSCALE_NETS if net.version == addr.version))


def phone_settings(cfg: dict) -> dict | None:
    """Phone access settings from the web section, None when it's off (the default).
    Raises PhoneError when it's on but has no usable key."""
    if not cfg.get("phone_access", False):
        return None
    token = str(cfg.get("phone_token") or os.getenv("STELLA_PHONE_TOKEN", "") or "").strip()
    if len(token) < MIN_TOKEN:
        raise PhoneError("it needs a key of at least 20 characters. Make one with "
                         "python scripts/phone_token.py and put it in config.local.yaml (web.phone_token)")
    return {"token": token}


def cookie_value(token: str) -> str:
    """What the phone's cookie holds: derived from the key, so the key itself never sits in a cookie."""
    return hmac.new(token.encode(), b"stella-phone-cookie-v1", hashlib.sha256).hexdigest()


def tailscale_names(timeout: float = 3.0) -> dict:
    """This PC's Tailscale name and addresses, if the Tailscale app is installed and running.
    Returns {} when it isn't (or takes too long). Never raises."""
    exe = shutil.which("tailscale")
    if not exe:
        win = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe"
        exe = str(win) if win.exists() else None
    if not exe:
        return {}
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        out = subprocess.run([exe, "status", "--json"], capture_output=True, text=True,
                             timeout=timeout, creationflags=flags)
        me = (json.loads(out.stdout or "{}") or {}).get("Self") or {}
        dns = str(me.get("DNSName") or "").rstrip(".")
        ips = [str(i) for i in (me.get("TailscaleIPs") or []) if is_tailscale(str(i))]
        if not ips:
            out = subprocess.run([exe, "ip", "-4"], capture_output=True, text=True,
                                 timeout=timeout, creationflags=flags)
            ips = [line.strip() for line in out.stdout.splitlines() if is_tailscale(line.strip())]
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
        return {}
    if not dns and not ips:
        return {}
    return {"dns": dns, "short": dns.split(".", 1)[0] if dns else "", "ips": ips}


def phone_addresses(port: int, names: dict | None = None) -> list[str]:
    """The addresses to open on a phone, best first (short name, full name, then the 100.x address)."""
    names = tailscale_names() if names is None else names
    hosts = [h for h in (names.get("short"), names.get("dns")) if h]
    hosts += [i for i in names.get("ips", []) if ":" not in i]
    seen: list[str] = []
    for h in hosts:
        url = f"http://{h}:{port}"
        if url not in seen:
            seen.append(url)
    return seen


class _DualStackServer(ThreadingHTTPServer):
    """Listens on every IPv4 and IPv6 address (Tailscale gives each device one of each)."""
    address_family = socket.AF_INET6

    def server_bind(self) -> None:
        try:                  # accept IPv4 too; if the OS won't, the caller falls back to IPv4 only
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        except (OSError, AttributeError) as e:
            raise OSError(f"no dual-stack sockets here ({e})") from None
        super().server_bind()


class Bus:
    """Tiny publish/subscribe hub. Anything can emit; every open page gets a copy."""

    def __init__(self, history: int = 120) -> None:
        self._subs: list[queue.Queue] = []
        self._lock = threading.Lock()
        self.history: collections.deque[dict] = collections.deque(maxlen=history)
        self.state = "booting"
        self.mode: dict = {}        # hands-free or text, and the wake hint ("Say "Hey Stella"")
        self.partial = ""           # the reply being written right now, for a page opened mid-sentence
        self.muted = False          # the mic is muted (from the tray icon): she isn't listening for her name
        self.turn: dict | None = None   # his message while she's still answering it (not in the chat file yet)
        self._watchers: list = []   # functions called with every event (the tray icon's tooltip)

    def emit(self, kind: str, **data) -> None:
        event = {"type": kind, "t": time.time(), **data}
        with self._lock:
            if kind == "state":
                self.state = data.get("state", self.state)
            elif kind == "mode":
                self.mode = dict(data)
            elif kind == "token":
                self.partial += data.get("text", "")
            elif kind in ("user", "reply", "error"):
                self.partial = ""
            if kind == "user":
                self.turn = dict(data)
            elif kind in ("reply", "error", "chat"):
                self.turn = None
            elif kind == "mute":
                self.muted = bool(data.get("on"))
            if kind in KEEP_EVENTS:
                self.history.append(event)
            subs = list(self._subs)
            watchers = list(self._watchers)
        for fn in watchers:
            try:
                fn(event)
            except Exception:  # noqa: BLE001  a broken watcher never stops her
                pass
        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                pass  # a stalled page just misses a few events

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=2000)
        with self._lock:
            self._subs.append(q)
        return q

    def watch(self, fn: Callable[[dict], None]) -> None:
        """Call fn(event) for every event, on whichever thread emitted it. Keep fn quick."""
        with self._lock:
            self._watchers.append(fn)

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)


class NullBus:
    """Used when the web page is off, so the rest of the code can always call bus.emit()."""
    state = "idle"
    muted = False

    def emit(self, kind: str, **data) -> None:
        pass

    def watch(self, fn) -> None:
        pass


class WebServer:
    def __init__(self, cfg: dict, bus: Bus, inbox: queue.Queue, hello: Callable[[], dict],
                 timers: Callable[[], list], log: Callable[[str], None] = print,
                 chats=None, on_stop: Callable[[], None] | None = None) -> None:
        self.host = str(cfg.get("host", "127.0.0.1"))
        self.port = int(cfg.get("port", 8765))
        self.bus, self.inbox, self.hello, self.timers, self.log = bus, inbox, hello, timers, log
        self.chats = chats          # stella.chats.ChatSession (None: chats are off)
        self.on_stop = on_stop      # the Stop button: stops her mid-reply right away (from this thread)
        self.phone_error = ""
        try:
            self._phone = phone_settings(cfg)
        except PhoneError as e:
            self._phone, self.phone_error = None, str(e)
        self._cookie = cookie_value(self._phone["token"]) if self._phone else ""
        self._fails: dict[str, list[float]] = {}
        self._noted: set[tuple[str, str]] = set()
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None

    @property
    def phone_on(self) -> bool:
        return self._phone is not None

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "", "::") else self.host
        return f"http://{host}:{self.port}"

    # ------------------------------------------------------------------ checks

    def client_ip(self, handler: BaseHTTPRequestHandler) -> str:
        """Who's asking, from the connection itself (never from a header)."""
        return str(handler.client_address[0])

    def note(self, ip: str, kind: str, line: str) -> None:
        """Log a line once per address and kind, so a noisy device can't flood the console."""
        with self._lock:
            if (ip, kind) in self._noted or len(self._noted) > 1000:
                return
            self._noted.add((ip, kind))
        self.log(line)

    def locked_out(self, ip: str) -> bool:
        now = time.monotonic()
        with self._lock:
            recent = [t for t in self._fails.get(ip, []) if now - t < LOCKOUT_SECONDS]
            self._fails[ip] = recent
            return len(recent) >= MAX_FAILS

    def _failed(self, ip: str) -> None:
        with self._lock:
            if len(self._fails) > 1000:
                self._fails.clear()
            self._fails.setdefault(ip, []).append(time.monotonic())

    def key_ok(self, given: str) -> bool:
        return bool(self._phone) and hmac.compare_digest(given.encode(), self._phone["token"].encode())

    def cookie_ok(self, header: str | None) -> bool:
        if not self._phone or not header:
            return False
        try:
            jar = SimpleCookie()
            jar.load(header)
        except CookieError:
            return False
        morsel = jar.get(COOKIE)
        return morsel is not None and hmac.compare_digest(morsel.value.encode(), self._cookie.encode())

    # ------------------------------------------------------------------ server

    def start(self) -> None:
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            who = "local"

            def log_message(self, *args):  # keep the console clean (and the key out of it)
                pass

            def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("X-Content-Type-Options", "nosniff")
                if code >= 400:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code: int, obj) -> None:
                self._send(code, json.dumps(obj).encode(), "application/json")

            def _refuse(self, code: int, message: str) -> None:
                """A plain page for the browser, JSON for the page's own calls."""
                path = self.path.split("?", 1)[0]
                if self.command == "GET" and path in ("/", "/index.html"):
                    html = (f"<!doctype html><meta name=viewport content='width=device-width'>"
                            f"<title>Stella</title><body style='font:16px system-ui;padding:24px'>"
                            f"<h3>Stella</h3><p>{message}</p>").encode()
                    return self._send(code, html, "text/html; charset=utf-8")
                return self._json(code, {"error": message})

            def _host_is_local(self) -> bool:
                host = (self.headers.get("Host") or "").strip().lower()
                if not host:
                    return True                          # old HTTP/1.0 tools send none
                name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
                name = name.strip("[]")
                return name in LOCAL_NAMES or is_loopback(name)

            def _gate(self) -> bool:
                """Decide who may go on. True: go ahead (self.who is "local" or "phone").
                False: the request already got its answer (refused, or the pairing redirect)."""
                ip = server.client_ip(self)
                if any(self.headers.get(h) for h in PROXY_HEADERS):
                    server.note(ip, "proxy", f"[web] refused a request through a proxy (from {ip}). "
                                "Open her page directly over Tailscale, not through tailscale serve/funnel.")
                    self._refuse(403, "Open Stella's page directly, not through a proxy.")
                    return False
                if is_loopback(ip):
                    if not self._host_is_local():
                        server.note(ip, "host", "[web] refused a request from this PC for another site's "
                                    "address (DNS rebinding?). Open her page at " + server.url)
                        self._refuse(403, f"Open Stella at {server.url}")
                        return False
                    self.who = "local"
                    return True
                if not server.phone_on or not is_tailscale(ip):
                    why = ("phone access is off" if not server.phone_on
                           else "only this PC and your Tailscale devices can open her page")
                    server.note(ip, "refused", f"[web] refused a visit from {ip} ({why})")
                    self._refuse(403, "This device can't open Stella's page.")
                    return False
                query = urlsplit(self.path).query
                keys = parse_qs(query, keep_blank_values=True).get("key") if query else None
                if keys is not None:
                    return self._pair(ip, keys[0].strip())
                if server.cookie_ok(self.headers.get("Cookie")):
                    self.who = "phone"
                    return True
                server.note(ip, "unpaired", f"[web] a Tailscale device that isn't paired yet tried to open her "
                            f"page ({ip}). Pair it with the link from python scripts/phone_token.py --link")
                self._refuse(401, "This phone isn't paired with Stella yet. On your PC run "
                             "<b>python scripts/phone_token.py --link</b> and open that link here once.")
                return False

            def _pair(self, ip: str, key: str) -> bool:
                if server.locked_out(ip):
                    self._refuse(429, "Too many wrong keys. Wait a minute and try again.")
                    return False
                if not server.key_ok(key):
                    server._failed(ip)
                    server.note(ip, "wrongkey", f"[web] wrong phone key from {ip}")
                    self._refuse(401, "That key didn't match. Get the link again with "
                                 "<b>python scripts/phone_token.py --link</b> on your PC.")
                    return False
                server.log(f"[web] paired a phone ({ip})")
                cookie = (f"{COOKIE}={server._cookie}; Path=/; Max-Age={COOKIE_DAYS * 86400}; "
                          "HttpOnly; SameSite=Strict")
                self._send(303, b"", "text/plain", {"Location": "/", "Set-Cookie": cookie})
                return False

            def _same_origin(self) -> bool:
                """POSTs must come from her own page, not another site in the same browser."""
                if self.headers.get("X-Stella") != "1":
                    return False
                origin = self.headers.get("Origin")
                if self.who == "local":
                    local = (server.url, f"http://localhost:{server.port}", f"http://[::1]:{server.port}")
                    return not origin or origin.rstrip("/") in local
                source = origin or self.headers.get("Referer") or ""
                parts = urlsplit(source) if source and source != "null" else None
                host = (self.headers.get("Host") or "").strip().lower()
                return bool(parts and parts.scheme in ("http", "https") and host
                            and parts.netloc.lower() == host)

            def do_GET(self):
                if not self._gate():
                    return
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    try:
                        body = PAGE.read_bytes()
                    except OSError:
                        return self._send(500, b"web page missing", "text/plain")
                    return self._send(200, body, "text/html; charset=utf-8")
                if path == "/api/timers":
                    return self._json(200, server.timers())
                if path == "/events":
                    return self._stream()
                if path in STATIC:
                    file, ctype = STATIC[path]
                    try:
                        return self._send(200, file.read_bytes(), ctype)
                    except OSError:
                        return self._send(404, b"not found", "text/plain")
                if path.startswith("/api/chats"):
                    return self._chats_get(path)
                return self._send(404, b"not found", "text/plain")

            def _chats_get(self, path: str):
                chats = server.chats
                if chats is None:
                    return self._json(404, {"error": "chats are off (memory.chats in config.yaml)"})
                if path == "/api/chats":
                    return self._json(200, {"active": chats.active, "chats": chats.store.list()})
                if path == "/api/chats/search":
                    query = urlsplit(self.path).query
                    q = (parse_qs(query).get("q") or [""])[0][:200] if query else ""
                    return self._json(200, {"query": q, "results": chats.store.search(q, limit=30)})
                return self._json(404, {"error": "not found"})

            def do_POST(self):
                if not self._gate():
                    return
                if not self._same_origin():
                    return self._json(403, {"error": "forbidden"})
                try:
                    length = max(0, min(int(self.headers.get("Content-Length") or 0), 20000))
                except ValueError:
                    length = 0
                try:
                    data = json.loads(self.rfile.read(length) or b"{}")
                except (json.JSONDecodeError, UnicodeDecodeError):
                    data = {}
                if not isinstance(data, dict):
                    data = {}
                path = self.path.split("?", 1)[0]
                if path == "/api/send":
                    text = str(data.get("text", "")).strip()[:2000]
                    if text:
                        server.inbox.put(("web", WebText(text, "phone" if self.who == "phone" else "typed")))
                    return self._json(200, {"ok": bool(text)})
                if path == "/api/stop":
                    if server.on_stop is not None:
                        try:
                            server.on_stop()
                        except Exception as e:  # noqa: BLE001  a failed stop must not kill the server thread
                            server.log(f"[web] stop failed: {e}")
                    server.inbox.put(("stop", None))
                    return self._json(200, {"ok": True})
                if path == "/api/regenerate":
                    if server.chats is None:
                        return self._json(404, {"error": "chats are off"})
                    server.inbox.put(("regen", None))
                    return self._json(200, {"ok": True})
                if path.startswith("/api/chats/"):
                    return self._chats_post(path, data)
                if path == "/api/listen":
                    if self.who != "local":     # her mic is on the PC; the phone types instead
                        return self._json(403, {"error": "the mic button only works on her PC"})
                    server.inbox.put(("listen", None))
                    return self._json(200, {"ok": True})
                return self._json(404, {"error": "not found"})

            def _chats_post(self, path: str, data: dict):
                from stella.chats import valid_id
                chats = server.chats
                if chats is None:
                    return self._json(404, {"error": "chats are off (memory.chats in config.yaml)"})
                action = path.rsplit("/", 1)[-1]
                chat_id = data.get("id")
                if action == "new":
                    server.inbox.put(("chat", {"action": "new"}))
                    return self._json(200, {"ok": True})
                if action not in ("open", "delete", "rename"):
                    return self._json(404, {"error": "not found"})
                if not valid_id(chat_id) or chats.store.get(chat_id) is None:
                    return self._json(404, {"error": "no such chat"})
                if action == "rename":
                    ok = chats.rename(chat_id, str(data.get("title", ""))[:200])
                    return self._json(200 if ok else 400, {"ok": ok})
                server.inbox.put(("chat", {"action": action, "id": chat_id}))   # the main loop does it
                return self._json(200, {"ok": True, "queued": True})

            def _stream(self):
                q = server.bus.subscribe()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    hello = {"type": "hello", "t": time.time(), "state": server.bus.state,
                             "history": list(server.bus.history), "partial": server.bus.partial,
                             "hint": server.bus.mode.get("hint", ""), "muted": server.bus.muted,
                             **server.hello(), "remote": self.who != "local"}
                    if server.chats is not None:
                        hello["chat"] = server.chats.current()
                        hello["turn"] = getattr(server.bus, "turn", None)
                    self.wfile.write(f"retry: 1500\ndata: {json.dumps(hello)}\n\n".encode())
                    self.wfile.flush()
                    while True:
                        try:
                            event = q.get(timeout=15)
                            chunk = f"data: {json.dumps(event)}\n\n"
                        except queue.Empty:
                            chunk = ": ping\n\n"  # keeps the connection alive
                        self.wfile.write(chunk.encode())
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                finally:
                    server.bus.unsubscribe(q)

        self._httpd = self._listen(Handler)
        self._httpd.daemon_threads = True
        threading.Thread(target=self._httpd.serve_forever, daemon=True, name="web").start()

    def _listen(self, handler) -> ThreadingHTTPServer:
        """Phone access off: just the configured address (127.0.0.1). On: every address, IPv4 and
        IPv6, since the checks above decide who gets in. Falls back to IPv4 if IPv6 is off."""
        if not self.phone_on:
            return ThreadingHTTPServer((self.host, self.port), handler)
        try:
            httpd = _DualStackServer(("::", self.port), handler)
            self.host = "::"
        except OSError:
            httpd = ThreadingHTTPServer(("0.0.0.0", self.port), handler)
            self.host = "0.0.0.0"
        return httpd

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()


class LevelMeter:
    """Streams mic and voice loudness (~15 times a second) so the orb can react to sound."""

    def __init__(self, bus: Bus, read_in: Callable[[], float], read_out: Callable[[], float]) -> None:
        self.bus, self.read_in, self.read_out = bus, read_in, read_out

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        quiet = 0
        while True:
            time.sleep(1 / 15)
            a, b = self.read_in(), self.read_out()
            if a < 0.002 and b < 0.002:
                quiet += 1
                if quiet > 2:          # after a short tail of zeros, stop sending until there's sound
                    continue
            else:
                quiet = 0
            self.bus.emit("level", mic=round(min(1.0, a * 8), 3), voice=round(min(1.0, b * 6), 3))
