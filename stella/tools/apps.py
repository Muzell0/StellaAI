"""Open apps and websites.

Apps open ONLY if Windows already lists them as apps (Start Menu, including Store apps like
Spotify), from a desktop shortcut, or from aliases you set in config.yaml under tools.apps.
That means the LLM can't run arbitrary programs or commands.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
import sys
import urllib.parse
import webbrowser
from pathlib import Path

from . import tool

IS_WINDOWS = sys.platform == "win32"

# Handy names that don't always show up as normal shortcuts.
BUILTIN_APPS = {
    "settings": "ms-settings:",
    "windows settings": "ms-settings:",
    "calculator": "calc.exe",
    "notepad": "notepad.exe",
    "file explorer": "explorer.exe",
    "explorer": "explorer.exe",
    "files": "explorer.exe",
    "task manager": "taskmgr.exe",
    "spotify": "spotify:",
    "steam": "steam://open/main",
}

SITES = {
    "youtube": "https://www.youtube.com",
    "github": "https://github.com",
    "roblox": "https://www.roblox.com",
    "roblox create": "https://create.roblox.com",
    "gmail": "https://mail.google.com",
    "google": "https://www.google.com",
    "google drive": "https://drive.google.com",
    "reddit": "https://www.reddit.com",
    "twitch": "https://www.twitch.tv",
    "netflix": "https://www.netflix.com",
    "amazon": "https://www.amazon.com",
    "claude": "https://claude.ai",
    "chess": "https://www.chess.com",
    "chess.com": "https://www.chess.com",
}

_SKIP = re.compile(r"uninstall|readme|read me|help|documentation|release notes|website|license|manual", re.I)
_cache: dict[str, str] | None = None


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _start_apps() -> dict[str, str]:
    """name -> launch target, from Windows' own app list plus desktop shortcuts. Cached."""
    global _cache
    if _cache is not None:
        return _cache
    apps: dict[str, str] = {}
    if IS_WINDOWS:
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "Get-StartApps | ConvertTo-Json -Compress"],
                capture_output=True, text=True, timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).stdout
            data = json.loads(out) if out.strip() else []
            for item in data if isinstance(data, list) else [data]:
                name, app_id = item.get("Name"), item.get("AppID")
                if name and app_id and not _SKIP.search(name):
                    apps[name] = f"shell:AppsFolder\\{app_id}"
        except Exception:
            pass
        folders = [
            Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs",
            Path(os.environ.get("PROGRAMDATA", "")) / "Microsoft/Windows/Start Menu/Programs",
            Path(os.environ.get("USERPROFILE", "")) / "Desktop",
            Path(os.environ.get("PUBLIC", "")) / "Desktop",
        ]
        for folder in folders:
            if not folder.is_dir():
                continue
            for f in folder.rglob("*"):
                if f.suffix.lower() in (".lnk", ".url", ".appref-ms") and not _SKIP.search(f.stem):
                    apps.setdefault(f.stem, str(f))
    _cache = apps
    return apps


def find_app(query: str, apps: dict[str, str]) -> tuple[str, str] | None:
    """Best match for a spoken app name, or None. Exact > starts with > contains > fuzzy."""
    q = _norm(query)
    if not q:
        return None
    best, best_score = None, 0.0
    for name, target in apps.items():
        n = _norm(name)
        if n == q:
            score = 1.0
        elif n.startswith(q + " ") or q.startswith(n + " "):
            score = 0.9
        elif f" {q} " in f" {n} ":
            score = 0.8
        else:
            score = difflib.SequenceMatcher(None, q, n).ratio() * 0.75
        # Prefer shorter names on ties ("Discord" over "Discord PTB").
        if score > best_score or (score == best_score and best and len(name) < len(best[0])):
            best, best_score = (name, target), score
    return best if best_score >= 0.55 else None


def _launch(target: str) -> None:
    if IS_WINDOWS:
        os.startfile(target)  # noqa: S606  (target comes only from the vetted app list)
    else:
        subprocess.Popen(["xdg-open", target])


@tool(
    "open_app",
    "Open an app installed on this PC, like Discord, Spotify, Steam, Roblox Studio, Chrome, or calculator.",
    {"name": {"type": "string", "description": "The app's name, as he said it"}},
    required=["name"],
)
def open_app(ctx, name: str) -> str:
    aliases = {_norm(k): str(v) for k, v in (ctx.config.get("apps") or {}).items()}
    key = _norm(name)
    if key in aliases:
        _launch(aliases[key])
        return f"Opened {name}."
    if key in BUILTIN_APPS:
        _launch(BUILTIN_APPS[key])
        return f"Opened {name}."
    if not IS_WINDOWS:
        return "error: opening apps only works on Windows right now"
    hit = find_app(name, _start_apps())
    if hit is None:
        return f"error: couldn't find an app called '{name}' in the Start Menu"
    _launch(hit[1])
    return f"Opened {hit[0]}."


def to_url(site: str) -> str | None:
    s = site.strip()
    key = _norm(s)
    if key in SITES:
        return SITES[key]
    if re.match(r"^https?://", s, re.I):
        return s
    if re.match(r"^[a-z]+:", s, re.I) and not re.match(r"^[\w.-]+:\d+", s):
        return None  # some other scheme (file:, javascript:, ...): refuse
    if " " not in s and "." in s:
        return "https://" + s
    return None


@tool(
    "open_website",
    "Open a website in his browser, like youtube, github, or roblox.com.",
    {"site": {"type": "string", "description": "A site name or address, like youtube or github.com/Muzell0"}},
    required=["site"],
)
def open_website(ctx, site: str) -> str:
    url = to_url(site)
    if url is None:
        return f"error: '{site}' isn't a website address; use web_search to look it up instead"
    webbrowser.open(url)
    return f"Opened {url}."


@tool(
    "web_search",
    "Open a Google search for something in his browser. Use when he asks to look something up or "
    "search for something. You can't read the results yourself.",
    {"query": {"type": "string", "description": "What to search for"}},
    required=["query"],
)
def web_search(ctx, query: str) -> str:
    webbrowser.open("https://www.google.com/search?q=" + urllib.parse.quote_plus(query.strip()))
    return f"Opened a search for '{query.strip()}' in the browser."
