"""Stella's web page: a local server so you can see and talk to her in your browser.

    http://127.0.0.1:8766      (only reachable from this computer by default; Pulsar keeps 8765)

How it works, no extra packages:
- GET  /           the page (stella/web/index.html)
- GET  /events     a live stream (Server-Sent Events) of everything Stella does: state changes,
                   your messages, her reply word by word, tool cards, timer alerts, audio levels
- POST /api/send   type a message (goes into the same queue as your voice)
- POST /api/listen like saying "Hey Stella": chime and listen
- GET  /api/timers running timers and upcoming alarms, for the countdowns
- POST /api/stop   the Stop button: she stops mid-reply (the same interrupt as talking over her)
- POST /api/regenerate   ask his last message again, replacing her last reply
- GET  /api/ping   {"app": "stella", "version", "mode", "busy"} from memory, no key needed on this PC
                   (a paired phone may ask too; anyone else gets the same refusal as every other route)
- POST /api/quit   close her cleanly. Only from this PC, and only with the key from the STELLA_ENGINE_TOKEN
                   environment variable in the X-Stella-Engine header (stella/standard.py). No key set: 403

Her chats (stella/chats.py), when memory.chats is on:
- GET  /api/chats              every chat, newest first, and which one is open
- GET  /api/chats/search?q=    chats that mention something, each with a snippet
- POST /api/chats/new | open | delete   {id}: queued for the main loop, so never mid-reply
- POST /api/chats/rename       {id, title}
- GET  /markdown.js            the page's safe markdown renderer (a static file)

Her brain and files (stella/models.py, stella/attachments.py; docs/MODELS_AND_FILES.md):
- GET  /api/models             installed chat models with fit badges, suggestions to pull yourself, warm-up
- POST /api/model              {name}: queued for the main loop, so a switch never lands mid-reply
- POST /api/attach             multipart files (field "files", optional "to": a batch still waiting, to add
                               to it): read and saved now, returned as the batch (accepted, with notes) plus
                               what was refused (with reasons). Its id goes with /api/send as "attachments"
- POST /api/attach/remove      {id, name}: take one file off a batch that's still waiting
- POST /api/attach/discard     {id}: drop a whole batch he attached but didn't send
- GET  /api/attachments/<id>/<name>   a saved file: pictures inline, everything else a download
- GET  /manifest.webmanifest, /sw.js, /icons/*.png   the installable phone app (home screen icon)
Every route, old and new, goes through the same access check (_gate) and POSTs through the same
X-Stella header and Origin check.

Safety: it only listens on 127.0.0.1, and POSTs need a custom header plus a matching Origin,
so a random website you visit can't send commands to Stella through your browser. Requests for
this PC must also name it (Host 127.0.0.1 or localhost), which stops DNS rebinding tricks.

Phone access (off by default, web.phone_access): the page also listens on your other network
addresses so your phone can open it over Tailscale. Then:
- This PC still needs no key, exactly as before.
- Tailscale devices (100.64.0.0/10, fd7a:115c:a1e0::/48) need the phone key once: open
  http://<pc>:8766/?key=KEY, the server sets an HttpOnly, SameSite=Strict cookie and sends you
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
from email import policy as email_policy
from email.parser import BytesHeaderParser
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, unquote, urlsplit

from stella import busy as saving
from stella import standard
from stella.remote import MIN_TOKEN

PAGE = Path(__file__).parent / "web" / "index.html"
_WEB = Path(__file__).parent / "web"
STATIC = {"/markdown.js": (_WEB / "markdown.js", "text/javascript; charset=utf-8"),
          # the installable phone app: manifest, service worker (page shell only) and home screen icons
          "/manifest.webmanifest": (_WEB / "manifest.webmanifest", "application/manifest+json"),
          "/sw.js": (_WEB / "sw.js", "text/javascript; charset=utf-8"),
          "/icons/stella-192.png": (_WEB / "icons" / "stella-192.png", "image/png"),
          "/icons/stella-512.png": (_WEB / "icons" / "stella-512.png", "image/png"),
          "/icons/stella-maskable-512.png": (_WEB / "icons" / "stella-maskable-512.png", "image/png"),
          "/icons/apple-touch-icon.png": (_WEB / "icons" / "apple-touch-icon.png", "image/png")}
STAGED_MAX, STAGED_SECONDS = 30, 2 * 3600    # files attached but not sent yet: how many, and for how long
KEEP_EVENTS = {"user", "reply", "announce", "error"}  # replayed to a freshly opened page

# ---- phone access over Tailscale
TAILSCALE_NETS = [ipaddress.ip_network(n) for n in ("100.64.0.0/10", "fd7a:115c:a1e0::/48")]
LOCAL_NAMES = {"127.0.0.1", "localhost", "::1"}
PROXY_HEADERS = ("X-Forwarded-For", "X-Forwarded-Host", "Forwarded", "X-Real-IP",
                 "Tailscale-User-Login", "Tailscale-Funnel-Request")
COOKIE = "stella_phone"
# On an iPhone, her home screen app keeps its own cookies (not Safari's), so it can pair right on that page.
PAIR_FORM = ("<form method=get action=/ style='display:flex;gap:8px;margin-top:12px'>"
             "<input name=key type=password autocomplete=off aria-label='Phone key' "
             "style='flex:1;font:16px system-ui;padding:8px'><button style='font:16px system-ui'>Pair</button></form>")
COOKIE_DAYS = 365                      # make a new key to sign every phone out
MAX_FAILS, LOCKOUT_SECONDS = 5, 60.0   # wrong keys from one address, then a minute's wait


class WebText(str):
    """A message typed on her page. It's a plain string (so everything that reads the queue still works),
    plus how it was sent: "typed" on this PC, "phone" over Tailscale, and any files he attached
    (stella.attachments.Attachment, with the id of their saved folder). A message that's only files counts
    as something to answer even though its text is empty."""
    via = "typed"
    attachments: list = []
    batch = ""

    def __new__(cls, text: str, via: str = "typed", attachments=None, batch: str = ""):
        obj = super().__new__(cls, text)
        obj.via = via
        obj.attachments = list(attachments or [])
        obj.batch = batch if obj.attachments else ""
        return obj

    def __bool__(self) -> bool:
        return bool(str(self)) or bool(self.attachments)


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


def parse_multipart(content_type: str, body: bytes) -> tuple[list[tuple[str, bytes]], dict]:
    """A multipart/form-data upload split into its files [(file name, bytes)] and its other fields
    {name: text}. Stdlib only (the cgi module is gone in new Pythons). A malformed body gives what it could
    read, never an exception."""
    head = BytesHeaderParser(policy=email_policy.HTTP).parsebytes(
        b"Content-Type: " + content_type.encode("latin-1", "replace") + b"\r\n\r\n")
    boundary = head.get_param("boundary")
    if not boundary or not isinstance(boundary, str) or len(boundary) > 200:
        return [], {}
    files, fields = [], {}
    for part in body.split(b"--" + boundary.encode("latin-1", "replace"))[1:]:
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        raw_head, sep, data = part.partition(b"\r\n\r\n")
        if not sep:
            continue
        if data.endswith(b"\r\n"):
            data = data[:-2]
        try:
            h = BytesHeaderParser(policy=email_policy.HTTP).parsebytes(raw_head + b"\r\n\r\n")
            name = h.get_param("name", header="content-disposition")
            filename = h.get_filename()
        except Exception:  # noqa: BLE001  a broken part is skipped
            continue
        fix = (lambda v: v.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
               if isinstance(v, str) else v)       # browsers send UTF-8 names as raw bytes
        name, filename = fix(name), fix(filename)
        if filename is not None:
            files.append((filename, data))
        elif isinstance(name, str) and len(fields) < 20:
            fields[name] = data[:2000].decode("utf-8", "replace")
    return files, fields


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
                 chats=None, on_stop: Callable[[], None] | None = None,
                 engine_token: str | None = None) -> None:
        self.host = str(cfg.get("host", "127.0.0.1"))
        self.port = int(cfg.get("port", standard.DEFAULT_PORT))
        self.bus, self.inbox, self.hello, self.timers, self.log = bus, inbox, hello, timers, log
        self.chats = chats          # stella.chats.ChatSession (None: chats are off)
        self.on_stop = on_stop      # the Stop button: stops her mid-reply right away (from this thread)
        # The app standard (stella/standard.py): what /api/ping reports, and what /api/quit calls.
        self.mode = "browser"       # "engine", "window" or "browser" (set by main)
        self.busy: Callable[[], bool] = lambda: False   # replying, talking (set by main); saving is added here
        self.on_quit: Callable[[], None] | None = None  # the same clean exit as the tray icon's Quit
        # The key /api/quit needs. None: read STELLA_ENGINE_TOKEN now (main passes it in, already taken out
        # of the environment). Empty: quit always says 403. Never logged, never sent anywhere.
        self._engine_token = str(os.environ.get(standard.TOKEN_ENV, "") if engine_token is None
                                 else engine_token).strip()
        # The model picker and attachments (set by main; None keeps those routes off with a plain answer)
        self.brain = None           # stella.brain.Brain: read only here (switching goes through the queue)
        self.data_dir = None        # her data folder: <data>/attachments, settings.json
        self.llm_cfg: dict = {}     # the llm: section (vram_reserve_mb)
        self.limits = None          # stella.attachments.Limits (attachments: in config.yaml)
        self._staged: collections.OrderedDict = collections.OrderedDict()   # id -> (time, Batch), not sent yet
        self._files_lock = threading.RLock()                                 # one change to a waiting batch at a time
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

    def ping(self) -> dict:
        """The app standard's ping: only what's already in memory, so it answers at once, whatever she's doing."""
        try:
            busy = bool(self.busy()) or saving.active()
        except Exception:  # noqa: BLE001  a broken check never breaks the ping
            busy = saving.active()
        return standard.ping_body(self.mode, busy)

    def quit_now(self) -> None:
        """Run the quit (after the answer went out). A failed quit is logged, never raised into the server."""
        try:
            if self.on_quit is not None:
                self.on_quit()
        except Exception as e:  # noqa: BLE001
            self.log(f"[web] quit failed: {e}")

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

    # ------------------------------------------------------------------ files attached, not sent yet

    def add_staged(self, batch, to=None, limits=None) -> dict:
        """A fresh upload: added to the batch still waiting with id `to` (the same message), or kept as a
        new one. Returns what the page shows: the whole waiting batch, plus what this upload refused."""
        from stella.attachments import merge
        refused = list(batch.rejected)
        with self._files_lock:
            with self._lock:
                waiting = self._staged.get(to) if isinstance(to, str) else None
            if waiting is not None and batch.accepted:
                refused += merge(waiting[1], batch, self.data_dir, limits)
                with self._lock:
                    self._staged[to] = (time.monotonic(), waiting[1])
                batch = waiting[1]
            elif waiting is not None:
                batch = waiting[1]
            elif batch.accepted:
                self.stage(batch)
        return self.batch_view(batch, refused)

    def remove_staged(self, batch_id, name):
        """Take one file off a batch that's still waiting. Returns the batch (maybe now empty, and then
        gone), or None when there's no such batch waiting."""
        from stella.attachments import drop
        if not isinstance(batch_id, str) or not isinstance(name, str):
            return None
        with self._files_lock:
            with self._lock:
                got = self._staged.get(batch_id)
            if got is None:
                return None
            drop(got[1], name)
            if not got[1].accepted:
                self.discard_staged(batch_id)
        return got[1]

    @staticmethod
    def batch_view(batch, refused=None) -> dict:
        """A batch for the page: no paths on this PC, and the refusals from the latest upload only."""
        out = batch.to_dict()
        out.pop("folder", None)
        for a in out["accepted"]:
            a.pop("path", None)
        out["rejected"] = list(refused or [])
        if not batch.accepted:
            out["id"] = None
        return out

    def stage(self, batch) -> None:
        """Keep a batch he attached until he sends it (or takes it off, or it's left for hours)."""
        now = time.monotonic()
        with self._lock:
            old = [k for k, (t, _) in self._staged.items() if now - t > STAGED_SECONDS]
            while len(self._staged) - len(old) >= STAGED_MAX:
                first = next(k for k in self._staged if k not in old)
                old.append(first)
            gone = [k for k in old if self._staged.pop(k, None) is not None]
            self._staged[batch.id] = (now, batch)
        self._discard_files(gone)

    def take_staged(self, batch_id):
        """The batch to send with a message, taken out of the waiting list (so it's sent once), or None."""
        if not isinstance(batch_id, str):
            return None
        with self._files_lock, self._lock:
            got = self._staged.pop(batch_id, None)
        return got[1] if got else None

    def discard_staged(self, batch_id) -> bool:
        """He removed the files before sending: forget them and delete their saved copies. Only a batch
        that's still waiting can be discarded; one that was sent belongs to its chat."""
        if not isinstance(batch_id, str):
            return False
        with self._lock:
            got = self._staged.pop(batch_id, None)
        if got:
            self._discard_files([batch_id])
        return bool(got)

    def _discard_files(self, ids) -> None:
        if not ids or self.data_dir is None:
            return
        from stella.attachments import discard_batch
        for batch_id in ids:
            discard_batch(self.data_dir, batch_id)

    # ------------------------------------------------------------------ server

    def start(self) -> None:
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            who = "local"
            unread = 0                   # how much of what was sent along hasn't been read yet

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
                if code >= 400 and self.unread:
                    self._read_the_rest()

            def _read_the_rest(self) -> None:
                """A refused request still has its body waiting. Hanging up on it makes Windows drop the whole
                connection, and the other side never sees the answer. So read it, but not much and not for long."""
                left, until = min(self.unread, 1 << 18), time.monotonic() + 2
                self.unread = 0
                try:
                    self.wfile.flush()
                    self.connection.settimeout(0.5)
                    while left > 0 and time.monotonic() < until:
                        chunk = self.rfile.read1(min(left, 1 << 16))
                        if not chunk:
                            break
                        left -= len(chunk)
                except OSError:
                    pass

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
                             "<b>python scripts/phone_token.py --link</b> and open that link here once. "
                             "Opened from your home screen? Paste the key (the part after key=) here:"
                             + PAIR_FORM)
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
                if path == "/api/ping":
                    return self._json(200, server.ping())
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
                if path == "/api/models":
                    return self._models_get()
                if path.startswith("/api/attachments/"):
                    return self._attachment_get(path)
                return self._send(404, b"not found", "text/plain")

            def _models_get(self):
                from stella import models
                brain = server.brain
                if brain is None:
                    return self._json(404, {"error": "the model picker isn't available"})
                cfg = {**server.llm_cfg, **brain.llm_settings()}
                listed = models.list_models(cfg, str(getattr(brain, "model", "") or ""))
                names = [m["name"] for m in listed.get("models", []) + listed.get("other", [])]
                reserve = int(server.llm_cfg.get("vram_reserve_mb", models.DEFAULT_RESERVE_MB) or
                              models.DEFAULT_RESERVE_MB)
                listed["suggestions"] = [s for s in models.suggestions(names, listed.get("vram"), reserve)
                                         if listed.get("provider") == "ollama"]
                listed["warm"] = str(getattr(brain, "warm_state", "") or "ready")
                listed["busy"] = server.bus.state in ("thinking", "speaking")
                return self._json(200, listed)

            def _attachment_get(self, path: str):
                from stella import attachments
                parts = path.split("/")          # ["", "api", "attachments", id, name]
                if server.data_dir is None or len(parts) != 5:
                    return self._send(404, b"not found", "text/plain")
                file = attachments.saved_file(server.data_dir, parts[3], unquote(parts[4]))
                if file is None:
                    return self._send(404, b"not found", "text/plain")
                try:
                    body = file.read_bytes()
                except OSError:
                    return self._send(404, b"not found", "text/plain")
                headers = attachments.serving_headers(file.name)
                ctype = headers.pop("Content-Type")
                headers.pop("X-Content-Type-Options", None)          # _send always adds nosniff
                headers.setdefault("Content-Security-Policy", "default-src 'none'; img-src 'self'; sandbox")
                return self._send(200, body, ctype, headers)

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
                try:
                    self.unread = max(0, int(self.headers.get("Content-Length") or 0))
                except ValueError:
                    self.unread = 0
                if not self._gate():
                    return
                if self.path.split("?", 1)[0] == "/api/quit":
                    return self._quit()
                if not self._same_origin():
                    return self._json(403, {"error": "forbidden"})
                if self.path.split("?", 1)[0] == "/api/attach":
                    return self._attach()
                try:
                    length = max(0, min(int(self.headers.get("Content-Length") or 0), 20000))
                except ValueError:
                    length = 0
                self.unread -= min(length, self.unread)
                try:
                    data = json.loads(self.rfile.read(length) or b"{}")
                except (json.JSONDecodeError, UnicodeDecodeError):
                    data = {}
                if not isinstance(data, dict):
                    data = {}
                path = self.path.split("?", 1)[0]
                if path == "/api/send":
                    text = str(data.get("text", "")).strip()[:2000]
                    files, batch_id = [], data.get("attachments")
                    if batch_id:
                        batch = server.take_staged(batch_id)
                        if batch is None:
                            return self._json(409, {"ok": False, "error": "those files aren't here any more. "
                                                    "Attach them again."})
                        files = batch.accepted
                    message = WebText(text, "phone" if self.who == "phone" else "typed", files,
                                      batch_id if files else "")
                    if message:
                        server.inbox.put(("web", message))
                    return self._json(200, {"ok": bool(message)})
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
                if path == "/api/model":
                    from stella.models import valid_name
                    if server.brain is None:
                        return self._json(404, {"error": "the model picker isn't available"})
                    name = data.get("name")
                    if not isinstance(name, str) or not valid_name(name):
                        return self._json(400, {"error": "that doesn't look like a model name"})
                    server.inbox.put(("model", name.strip()))     # the main loop switches, between replies
                    return self._json(200, {"ok": True, "queued": True})
                if path == "/api/attach/discard":
                    server.discard_staged(data.get("id"))
                    return self._json(200, {"ok": True})
                if path == "/api/attach/remove":
                    batch = server.remove_staged(data.get("id"), data.get("name"))
                    if batch is None:
                        return self._json(404, {"error": "those files aren't waiting any more"})
                    return self._json(200, server.batch_view(batch))
                if path == "/api/listen":
                    if self.who != "local":     # her mic is on the PC; the phone types instead
                        return self._json(403, {"error": "the mic button only works on her PC"})
                    server.inbox.put(("listen", None))
                    return self._json(200, {"ok": True})
                return self._json(404, {"error": "not found"})

            def _quit(self):
                """The app standard's quit: only from this PC (never over Tailscale), only with the engine key.
                Checked before the page's own X-Stella header rule, since a program, not her page, sends it."""
                ip = server.client_ip(self)
                given = self.headers.get(standard.TOKEN_HEADER)
                if self.who != "local" or not standard.token_ok(server._engine_token, given):
                    why = ("not from this PC" if self.who != "local" else
                           "quitting this way is off (no engine key set)" if not server._engine_token else
                           "no key sent" if not given else "wrong key")
                    server.note(ip, "quit", f"[web] refused a request to quit ({why})")
                    return self._json(403, {"error": "forbidden"})
                if server.on_quit is None:
                    return self._json(503, {"error": "she can't be closed this way right now"})
                server.log("[web] asked to quit by the program that started her; saving and closing")
                self._json(200, {"ok": True})
                try:
                    self.wfile.flush()
                except OSError:
                    pass
                threading.Thread(target=server.quit_now, daemon=True, name="quit").start()

            def _attach(self):
                from stella import attachments
                if server.brain is None or server.data_dir is None:
                    return self._json(404, {"error": "attachments aren't available"})
                limits = server.limits or attachments.Limits()
                ctype = self.headers.get("Content-Type") or ""
                if not ctype.lower().startswith("multipart/form-data"):
                    return self._json(415, {"error": "send the files as multipart/form-data"})
                try:
                    length = int(self.headers.get("Content-Length") or "")
                except ValueError:
                    return self._json(411, {"error": "the upload needs a Content-Length"})
                # The hard cap, checked before reading a byte: every file at the limit, plus room for the
                # form's own headers. One file over the limit still gets a plain reason from prepare().
                cap = int(limits.max_files * limits.max_file_mb * 1024 * 1024) + 1024 * 1024
                if length < 0 or length > cap:
                    return self._json(413, {"error": f"too big: at most {limits.max_files} files of "
                                                     f"{limits.max_file_mb:g} MB each"})
                self.unread = 0
                body, left = bytearray(), length
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    body += chunk
                    left -= len(chunk)
                files, fields = parse_multipart(ctype, bytes(body))
                del body
                if not files:
                    return self._json(400, {"error": "no files in that upload"})
                try:
                    batch = attachments.prepare_for(server.brain, files, server.data_dir, limits, server.llm_cfg)
                except Exception as e:  # noqa: BLE001  a bad file never takes the server down
                    server.log(f"[web] couldn't take those files: {e}")
                    return self._json(500, {"error": "couldn't read those files"})
                return self._json(200, server.add_staged(batch, fields.get("to"), limits))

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
                    if server.limits is not None and server.brain is not None and server.data_dir is not None:
                        hello["attach"] = {"max_file_mb": server.limits.max_file_mb,
                                           "max_files": server.limits.max_files}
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
