"""Words Whisper should expect: her name, yours, and the names of your apps and things.

Whisper hears "Pulsar" as "pulse are" and "Roblox Studio" as "row blocks studio" unless it's told
those words exist. faster-whisper takes a list of them (hotwords), and this builds that list, most
important first:

    1. stt.hotwords        (just "Stella" by default)
    2. assistant.user_name and wake.names
    3. stt.extra_words     (yours, in config.local.yaml: friends, games, places)
    4. your app shortcuts  (tools.apps), Pulsar if it's on, your weather city
    5. desktop shortcuts, then Start Menu apps (Windows only; found in the background)

Whisper only reads so much of it, so the list is capped. Names everyone knows (Microsoft Edge,
Notepad) are skipped: Whisper already gets those right, and they'd crowd out the odd ones.
"""

from __future__ import annotations

import re

MAX_CHARS = 420          # Whisper reads at most ~220 tokens of hotwords; stay well under
_COMMON = re.compile(
    r"^(microsoft|windows|nvidia|intel|amd|realtek|dell|hp|lenovo|asus|acer|google chrome|"
    r"internet explorer|uninstall|control panel|command prompt|powershell|notepad|paint|"
    r"calculator|settings|file explorer|task manager|snipping tool|character map|"
    r"magnifier|narrator|on-screen keyboard|remote desktop|registry editor|"
    r"system information|odbc|iscsi|recovery drive|disk cleanup|steps recorder|"
    r"administrative tools|resource monitor|performance monitor|event viewer|services)\b",
    re.I,
)
_SUFFIX = re.compile(r"\s*(\(.*?\)|\bx64\b|\bx86\b|\b\d+(\.\d+)+\b|\bbeta\b|\blauncher\b)\s*", re.I)


def clean(name: str) -> str:
    """'Roblox Studio (x64) 2.0.1' -> 'Roblox Studio'."""
    return re.sub(r"\s+", " ", _SUFFIX.sub(" ", str(name))).strip(" -_.")


def _words(value) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [w.strip() for w in re.split(r"[,\n]", value) if w.strip()]
    return [str(w).strip() for w in value if str(w).strip()]


def config_words(cfg: dict) -> list[str]:
    """Everything from the config, most important first (steps 1 to 4 above)."""
    stt = cfg.get("stt", {}) or {}
    tools = cfg.get("tools", {}) or {}
    words = _words(stt.get("hotwords", "Stella"))
    words += _words((cfg.get("assistant", {}) or {}).get("user_name"))
    words += _words((cfg.get("wake", {}) or {}).get("names"))
    words += _words(stt.get("extra_words"))
    words += list((tools.get("apps") or {}).keys())
    if (tools.get("pulsar") or {}).get("enabled"):
        words.append("Pulsar")
    city = str((tools.get("weather") or {}).get("location") or "")
    if city and not re.search(r"\d", city):           # a city name, not coordinates
        words.append(city.split(",")[0])
    return words


def build(first: list[str], apps: list[str] | None = None, max_chars: int = MAX_CHARS) -> str:
    """One comma-separated hotword string: `first` in order, then app names, no repeats, capped."""
    out: list[str] = []
    seen: set[str] = set()
    used = 0
    for i, raw in enumerate(list(first) + list(apps or [])):
        word = clean(raw)
        key = word.lower()
        is_app = i >= len(first)
        if not word or key in seen:
            continue
        if is_app and (_COMMON.search(word) or len(word.split()) > 3 or len(word) > 28):
            continue
        if used + len(word) + 2 > max_chars:
            if is_app:
                break
            continue
        seen.add(key)
        out.append(word)
        used += len(word) + 2
    return ", ".join(out)


def installed_apps() -> list[str]:
    """Desktop shortcuts first (you put those there), then the rest of the Start Menu. Windows only;
    empty anywhere else or if Windows won't say."""
    try:
        from .tools import apps as apps_tool
        found = apps_tool._start_apps()
    except Exception:
        return []
    desktop = [n for n, t in found.items() if "desktop" in str(t).lower()]
    rest = sorted((n for n in found if n not in desktop), key=len)
    return desktop + rest
