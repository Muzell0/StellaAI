"""Pulsar: his own music player. Stella plays, pauses, skips, searches, and says what's on,
through Pulsar's local API (the same one its web page and phone use).

Off by default. Turn it on in config.local.yaml:

    tools:
      pulsar:
        enabled: true
        url: http://127.0.0.1:8765     # host and port from pulsar.toml

Pulsar's routes used here (pulsar/routes/api.py in the Pulsar repo):

    POST /api/play-query        {"query", "mode": now|next|queue, "radio"}  search and play in one call
    POST /api/player/<action>   pause, resume, toggle, next, previous
    POST /api/player/volume     {"value": 0.0 to 1.0}
    GET  /api/player            the player's state (volume, what's on)
    GET  /api/now-playing       {"playing", "track", "say"}
    GET  /api/search?q=...      {"tracks": [...]}
    GET  /api/info              {"name": "Pulsar", "version", ...}

Pulsar's answers carry a "say" line made to be spoken, so Stella mostly passes those through.
On this PC Pulsar needs no token. If Pulsar runs on another PC with a token set, put the token in
.env as PULSAR_TOKEN (never in config files or code); it goes in the X-Pulsar-Token header.
"""

from __future__ import annotations

import os
from urllib.parse import urlsplit

from stella.standard import DEFAULT_PORT

from . import tool

DEFAULT_URL = "http://127.0.0.1:8765"
_clients: dict = {}


class PulsarError(Exception):
    """Something to say instead of an answer from Pulsar."""


def settings(cfg: dict | None) -> dict:
    """tools.pulsar from config, with defaults filled in."""
    pc = (cfg or {}).get("pulsar") or {}
    url = str(pc.get("url") or DEFAULT_URL).strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    url = url.replace("://localhost", "://127.0.0.1")   # localhost adds ~2 s on Windows
    token = str(os.getenv(str(pc.get("token_env") or "PULSAR_TOKEN"), "") or pc.get("token") or "").strip()
    return {"enabled": bool(pc.get("enabled", False)), "url": url, "token": token,
            "timeout": float(pc.get("timeout", 20) or 20)}


def _client(ctx):
    import httpx

    s = settings(ctx.config)
    key = (s["url"], s["token"], s["timeout"])
    c = _clients.get(key)
    if c is None:
        headers = {"X-Pulsar-Token": s["token"]} if s["token"] else {}
        c = httpx.Client(base_url=s["url"], timeout=httpx.Timeout(s["timeout"], connect=3.0), headers=headers)
        _clients[key] = c
    return c, s["url"]


def _call(ctx, method: str, path: str, **kw) -> dict:
    import httpx

    client, url = _client(ctx)
    try:
        r = client.request(method, path, **kw)
    except httpx.ConnectError:
        raise PulsarError(f"Pulsar isn't running (nothing answered at {url}).") from None
    except httpx.TimeoutException:
        raise PulsarError("Pulsar took too long to answer.") from None
    try:
        data = r.json()
    except ValueError:
        data = {}
    if r.status_code == 401:
        raise PulsarError("Pulsar wants a token: put PULSAR_TOKEN=... (the token from pulsar.toml) in .env.")
    if r.status_code == 404 and not isinstance(data.get("detail"), str):
        raise PulsarError(f"Something at {url} answered, but it isn't Pulsar. Check tools.pulsar.url.")
    if r.status_code >= 400:
        detail = data.get("detail")
        raise PulsarError(detail if isinstance(detail, str) and detail else f"Pulsar couldn't do that ({r.status_code}).")
    return data if isinstance(data, dict) else {}


def _artists(track: dict) -> str:
    return ", ".join(track.get("artists") or []) or "Unknown artist"


def _no_tab(data: dict) -> str:
    return "" if data.get("has_output", True) else " (No Pulsar tab is open to play it, though.)"


def check(cfg: dict | None) -> str:
    """One line for the boot log: is Pulsar there?"""
    import httpx

    s = settings(cfg)
    try:
        r = httpx.get(f"{s['url']}/api/info", timeout=1.5,
                      headers={"X-Pulsar-Token": s["token"]} if s["token"] else {})
        info = r.json() if r.status_code == 200 else {}
    except Exception:
        return f"not running right now ({s['url']}); she'll reach it once it's up"
    if info.get("name") == "Pulsar":
        return f"connected to Pulsar {info.get('version', '')} at {s['url']}".replace("  ", " ")
    return f"something else is answering at {s['url']} (not Pulsar). Check tools.pulsar.url"


def port_clash(cfg: dict) -> str | None:
    """Pulsar keeps 8765 and her page has its own port, 8766, so they only collide if he set them equal
    (web.port in config.local.yaml, or Pulsar moved to 8766). Say so if they would."""
    s = settings(cfg.get("tools"))
    web = cfg.get("web") or {}
    if not s["enabled"] or not web.get("enabled", True):
        return None
    parts = urlsplit(s["url"])
    port = parts.port or (443 if parts.scheme == "https" else 80)
    local = (parts.hostname or "") in ("127.0.0.1", "localhost", "0.0.0.0", "::1")
    if local and port == int(web.get("port", DEFAULT_PORT) or DEFAULT_PORT):
        fix = ("take web.port out of config.local.yaml (her page's own port is 8766)" if port != DEFAULT_PORT
               else "put Pulsar back on 8765 (port in pulsar.toml and tools.pulsar.url)")
        return f"Pulsar and her own page both want port {port}. To fix it, {fix}."
    return None


# ---------------------------------------------------------------------- tools

@tool(
    "pulsar_play",
    "Play music in Pulsar, his music player: searches for a song, artist, album, or vibe and plays the best "
    "match. Use for 'play X', 'put on something chill', 'play X next', 'add X to the queue'.",
    {
        "query": {"type": "string", "description": "Song, artist, or vibe to search for, like 'Blinding Lights' or 'lofi for studying'"},
        "when": {"type": "string", "enum": ["now", "next", "queue"],
                 "description": "now = play it now (default), next = right after this song, queue = at the end"},
        "radio": {"type": "boolean", "description": "Keep similar songs coming after it (for a vibe or 'songs like X')"},
    },
    required=["query"],
)
def pulsar_play(ctx, query: str, when: str = "now", radio: bool = False) -> str:
    query = str(query or "").strip()[:200]
    if not query:
        return "error: say what to play"
    when = when if when in ("now", "next", "queue") else "now"
    try:
        data = _call(ctx, "POST", "/api/play-query", json={"query": query, "mode": when, "radio": bool(radio)})
    except PulsarError as e:
        return str(e)
    say = data.get("say") or "Done."
    extra = data.get("queued", 1) - 1
    if radio and extra > 0:
        say += f" Plus {extra} more like it."
    return say


@tool(
    "pulsar_control",
    "Control what's playing in Pulsar, his music player: pause, resume, toggle play/pause, skip to the next "
    "song, or go back to the previous one. Use these (not media keys) when he's listening in Pulsar.",
    {"action": {"type": "string", "enum": ["pause", "resume", "toggle", "next", "previous"]}},
    required=["action"],
)
def pulsar_control(ctx, action: str) -> str:
    if action not in ("pause", "resume", "toggle", "next", "previous"):
        return "error: action must be pause, resume, toggle, next, or previous"
    try:
        data = _call(ctx, "POST", f"/api/player/{action}")
        if action in ("next", "previous", "toggle"):
            return _call(ctx, "GET", "/api/now-playing").get("say", "Done.") + _no_tab(data)
    except PulsarError as e:
        return str(e)
    if action == "pause":
        return "Paused."
    return "Back on." + _no_tab(data)


@tool(
    "pulsar_now_playing",
    "Say what's playing in Pulsar, his music player (song and artist), or that nothing is.",
)
def pulsar_now_playing(ctx) -> str:
    try:
        return _call(ctx, "GET", "/api/now-playing").get("say") or "Nothing's playing right now."
    except PulsarError as e:
        return str(e)


@tool(
    "pulsar_volume",
    "Set Pulsar's volume (his music player, not the PC's): an exact percent, or turn it up or down by some.",
    {
        "percent": {"type": "integer", "description": "Set it to this, 0 to 100"},
        "change": {"type": "integer", "description": "Or change it by this much, like 10 (up) or -10 (down)"},
    },
)
def pulsar_volume(ctx, percent: int | None = None, change: int | None = None) -> str:
    try:
        if percent is None:
            if change is None:
                return "error: give a percent or a change"
            now = float(_call(ctx, "GET", "/api/player").get("volume", 1.0))
            percent = round(now * 100) + int(change)
        percent = max(0, min(100, int(percent)))
        _call(ctx, "POST", "/api/player/volume", json={"value": percent / 100})
    except PulsarError as e:
        return str(e)
    except (TypeError, ValueError):
        return "error: percent and change must be numbers"
    return f"Pulsar's volume is at {percent}."


@tool(
    "pulsar_search",
    "Look up songs in Pulsar without playing anything, to answer 'what songs does X have' or to find the "
    "right one before playing it with pulsar_play.",
    {"query": {"type": "string", "description": "Song, artist, or album to look up"}},
    required=["query"],
)
def pulsar_search(ctx, query: str) -> str:
    query = str(query or "").strip()[:200]
    if not query:
        return "error: say what to look for"
    try:
        tracks = _call(ctx, "GET", "/api/search", params={"q": query}).get("tracks") or []
    except PulsarError as e:
        return str(e)
    if not tracks:
        return f"Pulsar found nothing for '{query}'."
    lines = [f"{i}. {t.get('title', '?')} by {_artists(t)}" + (f" ({t['album']})" if t.get("album") else "")
             for i, t in enumerate(tracks[:5], 1)]
    return f"Top results for '{query}':\n" + "\n".join(lines)
