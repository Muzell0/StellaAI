"""Stella's web page: a local server so you can see and talk to her in your browser.

    http://127.0.0.1:8765      (only reachable from this computer by default)

How it works, no extra packages:
- GET  /           the page (stella/web/index.html)
- GET  /events     a live stream (Server-Sent Events) of everything Stella does: state changes,
                   your messages, her reply word by word, tool cards, timer alerts, audio levels
- POST /api/send   type a message (goes into the same queue as your voice)
- POST /api/listen like saying "Hey Stella": chime and listen
- GET  /api/timers running timers and upcoming alarms, for the countdowns

Safety: it only listens on 127.0.0.1, and POSTs need a custom header plus a matching Origin,
so a random website you visit can't send commands to Stella through your browser.
"""

from __future__ import annotations

import collections
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

PAGE = Path(__file__).parent / "web" / "index.html"
KEEP_EVENTS = {"user", "reply", "announce", "error"}  # replayed to a freshly opened page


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
                 timers: Callable[[], list]) -> None:
        self.host = str(cfg.get("host", "127.0.0.1"))
        self.port = int(cfg.get("port", 8765))
        self.bus, self.inbox, self.hello, self.timers = bus, inbox, hello, timers
        self._httpd: ThreadingHTTPServer | None = None

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "") else self.host
        return f"http://{host}:{self.port}"

    def start(self) -> None:
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # keep the console clean
                pass

            def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code: int, obj) -> None:
                self._send(code, json.dumps(obj).encode(), "application/json")

            def do_GET(self):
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
                return self._send(404, b"not found", "text/plain")

            def _allowed(self) -> bool:
                if self.headers.get("X-Stella") != "1":
                    return False
                origin = self.headers.get("Origin")
                if origin and origin.rstrip("/") not in (server.url, f"http://localhost:{server.port}"):
                    return False
                return True

            def do_POST(self):
                if not self._allowed():
                    return self._json(403, {"error": "forbidden"})
                length = min(int(self.headers.get("Content-Length") or 0), 20000)
                try:
                    data = json.loads(self.rfile.read(length) or b"{}")
                except json.JSONDecodeError:
                    data = {}
                path = self.path.split("?", 1)[0]
                if path == "/api/send":
                    text = str(data.get("text", "")).strip()[:2000]
                    if text:
                        server.inbox.put(("web", text))
                    return self._json(200, {"ok": bool(text)})
                if path == "/api/listen":
                    server.inbox.put(("listen", None))
                    return self._json(200, {"ok": True})
                return self._json(404, {"error": "not found"})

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
                             **server.hello()}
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

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._httpd.daemon_threads = True
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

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
