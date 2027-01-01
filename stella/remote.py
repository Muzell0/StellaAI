"""Keychain remote: a tiny HTTP endpoint an ESP32 button (or anything on your Wi-Fi) can press.

Off by default. Turn it on in config.local.yaml:

    remote:
      enabled: true
      host: 0.0.0.0        # 127.0.0.1 = this PC only. 0.0.0.0 = your home network can reach it (LAN only)
      port: 8770
      token: <paste the output of: python scripts/remote_token.py>

What it answers (every request needs the token, in an "Authorization: Bearer <token>" header):

    POST /remote/wake      like saying "Hey Stella": chime and listen (cuts her off if she's talking)
    POST /remote/talk      hold-to-talk pressed: listen, and wait out longer pauses while it's held
    POST /remote/release   hold-to-talk let go: send what you said right away
    POST /remote/stop      stop talking / stop listening, back to waiting
    GET  /remote/status    is she up, and what is she doing (idle, listening, speaking...)

Safety:
- Separate from her web page, which stays on 127.0.0.1 only (or, with web.phone_access, also your
  Tailscale devices with their own key; see stella/web.py). This is the one thing that can be
  opened to the LAN, and all it can do is the four button presses above.
- Answers only this computer and private home-network addresses (192.168.x.x, 10.x.x.x,
  172.16-31.x.x, link-local). Anything else gets a 403, even with the right token.
- The token is made on your PC (scripts/remote_token.py), lives in config.local.yaml or the
  STELLA_REMOTE_TOKEN environment variable, and is never in the code. It won't start without one,
  or with a short one. Five wrong tokens from one address lock that address out for a minute.
- Plain HTTP: fine on your own Wi-Fi, never forward this port on your router.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

ACTIONS = ("wake", "talk", "release", "stop")
MIN_TOKEN = 20
MAX_FAILS, LOCKOUT_SECONDS = 5, 60.0
DEFAULT_PORT = 8770

_LAN = [ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16",   # IPv4
    "::1/128", "fc00::/7", "fe80::/10")]                                                  # IPv6


class RemoteError(Exception):
    """The remote can't start, explained in plain words."""


def make_token() -> str:
    """A fresh random token (about 43 characters). Made on your PC, never sent anywhere."""
    return secrets.token_urlsafe(32)


def is_lan(ip: str) -> bool:
    """True for this computer and private home-network addresses, False for everything else."""
    try:
        addr = ipaddress.ip_address(str(ip).split("%", 1)[0])
    except ValueError:
        return False
    if addr.version == 6 and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return any(addr in net for net in _LAN if net.version == addr.version)


def remote_settings(cfg: dict) -> dict | None:
    """The remote's settings, or None when it's off (the default)."""
    rc = cfg.get("remote") or {}
    if not rc.get("enabled", False):
        return None
    return {
        "host": str(rc.get("host") or "127.0.0.1"),
        "port": int(rc.get("port") or DEFAULT_PORT),
        "token": str(rc.get("token") or os.getenv("STELLA_REMOTE_TOKEN", "") or "").strip(),
    }


class RemoteServer:
    def __init__(self, settings: dict, on_press: Callable[[str], None],
                 status: Callable[[], dict] | None = None) -> None:
        self.host = str(settings.get("host") or "127.0.0.1")
        self.port = int(settings.get("port") or DEFAULT_PORT)
        self._token = str(settings.get("token") or "")
        if len(self._token) < MIN_TOKEN:
            raise RemoteError("it needs a token of at least 20 characters. Make one with "
                              "python scripts/remote_token.py and put it in config.local.yaml (remote.token)")
        if self.host not in ("0.0.0.0", "localhost") and not is_lan(self.host):
            raise RemoteError(f"remote.host {self.host} isn't this PC or a home-network address (LAN only)")
        self.on_press = on_press
        self.status = status or (lambda: {})
        self._fails: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "localhost") else self.host
        return f"http://{host}:{self.port}"

    # ------------------------------------------------------------------ checks

    def locked_out(self, ip: str) -> bool:
        now = time.monotonic()
        with self._lock:
            recent = [t for t in self._fails.get(ip, []) if now - t < LOCKOUT_SECONDS]
            self._fails[ip] = recent
            return len(recent) >= MAX_FAILS

    def _failed(self, ip: str) -> None:
        with self._lock:
            self._fails.setdefault(ip, []).append(time.monotonic())

    def token_ok(self, headers) -> bool:
        given = headers.get("Authorization", "")
        given = given[7:].strip() if given.lower().startswith("bearer ") else headers.get("X-Stella-Token", "")
        return hmac.compare_digest(given.encode(), self._token.encode())

    # ------------------------------------------------------------------ server

    def start(self) -> None:
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _json(self, code: int, obj: dict) -> None:
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _gate(self) -> bool:
                """True if this request may go on (it already got its error answer otherwise)."""
                try:
                    length = max(0, min(int(self.headers.get("Content-Length") or 0), 1024))
                except ValueError:        # a junk header shouldn't take the handler down
                    length = 0
                if length:
                    self.rfile.read(length)        # the body is ignored; just don't leave it hanging
                ip = self.client_address[0]
                if not is_lan(ip):
                    self._json(403, {"error": "LAN only"})
                    return False
                if server.locked_out(ip):
                    self._json(429, {"error": "too many wrong tokens; wait a minute"})
                    return False
                if not server.token_ok(self.headers):
                    server._failed(ip)
                    self._json(401, {"error": "wrong or missing token"})
                    return False
                return True

            def do_GET(self):
                if not self._gate():
                    return
                if self.path.split("?", 1)[0] == "/remote/status":
                    return self._json(200, {"ok": True, **server.status()})
                return self._json(404, {"error": "not found"})

            def do_POST(self):
                if not self._gate():
                    return
                path = self.path.split("?", 1)[0]
                action = path.removeprefix("/remote/") if path.startswith("/remote/") else ""
                if action not in ACTIONS:
                    return self._json(404, {"error": "not found", "actions": list(ACTIONS)})
                try:
                    server.on_press(action)
                except Exception as e:      # never let a press take the server down
                    return self._json(500, {"error": str(e)})
                return self._json(200, {"ok": True, "action": action, **server.status()})

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._httpd.daemon_threads = True
        threading.Thread(target=self._httpd.serve_forever, daemon=True, name="remote").start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
