"""The app standard: how another program (a launcher or hub on this PC) can start, check and stop Stella.

Stella never looks for such a program, waits for it or reads its files. These are just doors she opens:

    GET  /api/ping   no key needed from this PC: {"app": "stella", "version", "mode", "busy"}
                     mode: "engine" (started with --engine, no window), "window" (her own app window)
                     or "browser" (a browser tab). busy: she's replying, talking or saving right now.
    POST /api/quit   needs the key from the STELLA_ENGINE_TOKEN environment variable, sent in the
                     X-Stella-Engine header. No key set means it always answers 403.

    main.py --engine      start with no window and no console input (the page and the mic still work)
    main.py --no-update   accepted and ignored (only launch.py updates; it skips that with the same flag)

Standard library only: launch.py uses this before her packages are installed.
"""

from __future__ import annotations

import hmac
import json
import os
import urllib.error
import urllib.request

from stella import __version__

APP_ID = "stella"
VERSION = __version__
DEFAULT_PORT = 8766            # Pulsar (his music player) keeps 8765; ports are fixed and never shared
TOKEN_ENV = "STELLA_ENGINE_TOKEN"
TOKEN_HEADER = "X-Stella-Engine"
MODES = ("engine", "window", "browser")


def take_engine_token(env=None) -> str:
    """The engine key, taken OUT of the environment so the programs she starts (her voice server, the
    browser, Ollama) never inherit it. Empty when none was set."""
    env = os.environ if env is None else env
    return str(env.pop(TOKEN_ENV, "") or "").strip()


def token_ok(expected: str | None, given: str | None) -> bool:
    """Constant-time check of the X-Stella-Engine header. No key set (or none sent) is always a no."""
    if not expected or not given:
        return False
    return hmac.compare_digest(given.encode("utf-8", "replace"), expected.encode("utf-8", "replace"))


def ping_body(mode: str, busy: bool) -> dict:
    return {"app": APP_ID, "version": VERSION, "mode": mode if mode in MODES else "browser", "busy": bool(busy)}


def local_url(port: int) -> str:
    return f"http://127.0.0.1:{int(port)}"


def running(port: int, timeout: float = 0.8) -> dict | None:
    """Is a copy of Stella already answering on this PC's port? Her ping, or None. Never raises."""
    req = urllib.request.Request(local_url(port) + "/api/ping", headers={"Accept": "application/json"})
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never through a proxy
        with opener.open(req, timeout=timeout) as r:
            data = json.loads(r.read(4096) or b"{}")
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("app") == APP_ID else None


def configured_port(config: str | None = None) -> int:
    """web.port from config.yaml and config.local.yaml (his own setting wins), or the default.
    Works even when PyYAML isn't installed yet (then it's the default)."""
    try:
        from stella.config import load_config
        return int((load_config(config).get("web") or {}).get("port") or DEFAULT_PORT)
    except Exception:  # noqa: BLE001  no PyYAML yet, a broken config...: main.py explains those
        return DEFAULT_PORT


class _Tee:
    """Writes to several streams at once (the console, if there is one, and her log file)."""

    encoding = "utf-8"

    def __init__(self, *streams) -> None:
        self.streams = [s for s in streams if s is not None]

    def write(self, text: str) -> int:
        for s in self.streams:
            try:
                s.write(text)
            except Exception:  # noqa: BLE001  a closed console never stops her
                pass
        return len(text)

    def flush(self) -> None:
        for s in self.streams:
            try:
                s.flush()
            except Exception:  # noqa: BLE001
                pass

    def isatty(self) -> bool:
        return False


def log_to_file(folder, name: str = "stella.log"):
    """Engine mode has no console to read, so everything she prints also goes to <folder>/stella.log
    (the last run's is kept as stella.previous.log). Returns the log's path, or None if it can't be made."""
    from pathlib import Path
    import sys
    folder = Path(folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        if path.exists():
            os.replace(path, folder / name.replace(".log", ".previous.log"))
        f = open(path, "w", encoding="utf-8", errors="replace", buffering=1)
    except OSError:
        return None
    sys.stdout = _Tee(sys.stdout, f)
    sys.stderr = _Tee(sys.stderr, f)
    return path
