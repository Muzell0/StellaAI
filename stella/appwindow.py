"""Her page in its own window, like a desktop app, instead of a tab in your browser.

Microsoft Edge (or Google Chrome) can show one web page as a plain window with no address bar or tabs:
its "app mode" (msedge --app=http://127.0.0.1:8766/). Stella uses that with a browser profile of her own
(in her data folder), so the window never mixes with your browser's tabs, history or sign-ins, and the
browser remembers the window's size and place for next time.

    web.open_as: window    her own window (the default on Windows)
                 browser   a normal tab in your default browser (the default elsewhere)
                 none      don't open anything when she starts (the tray icon can still open her page)

Finding the browser: Edge first (every Windows 10 and 11 PC has it), from the registry's App Paths and
then the usual install folders; then Chrome the same way. Neither found, or it won't start: a normal
browser tab instead, so she always opens somehow.

Standard library only. Nothing here runs a browser in the tests: the finder and the launcher take fakes.
"""

from __future__ import annotations

import ntpath
import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import Callable

CHOICES = ("window", "browser", "none")
FIRST_SIZE = (1180, 860)          # only the first time: after that the browser remembers his size
PROFILE = "app-window"            # folder in her data folder for the window's own browser profile

APP_PATHS = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
BROWSERS = (("edge", "msedge.exe", (r"Microsoft\Edge\Application\msedge.exe",)),
            ("chrome", "chrome.exe", (r"Google\Chrome\Application\chrome.exe",)))
UNIX_NAMES = (("edge", ("microsoft-edge", "microsoft-edge-stable")),
              ("chrome", ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")))


def open_as(webcfg: dict | None, platform: str | None = None) -> str:
    """How her page opens: web.open_as (window, browser or none). auto or unset: window on Windows,
    browser elsewhere. The old web.open_browser: false still means none."""
    cfg = webcfg or {}
    value = str(cfg.get("open_as", "auto") or "auto").strip().lower()
    if value in CHOICES:
        return value
    if cfg.get("open_browser", True) is False:
        return "none"
    return "window" if (platform or sys.platform) == "win32" else "browser"


def _registry_path(exe_name: str) -> str | None:
    """HKCU then HKLM App Paths\\<exe>: where Windows itself looks the program up."""
    try:
        import winreg
    except ImportError:
        return None
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, APP_PATHS + "\\" + exe_name) as key:
                value, _ = winreg.QueryValueEx(key, "")
        except OSError:
            continue
        if value:
            return str(value).strip().strip('"')
    return None


def find_browser(env=None, platform: str | None = None, registry: Callable[[str], str | None] = _registry_path,
                 is_file: Callable[[str], bool] = os.path.isfile,
                 which: Callable[[str], str | None] = shutil.which) -> tuple[str, str] | None:
    """("edge" or "chrome", path to the program), Edge first, or None."""
    env = os.environ if env is None else env
    if (platform or sys.platform) == "win32":
        roots = [env.get(k) for k in ("ProgramFiles(x86)", "ProgramFiles", "ProgramW6432", "LOCALAPPDATA")]
        for kind, exe, tails in BROWSERS:
            found = registry(exe)
            if found and is_file(found):
                return kind, found
            for root in roots:
                for tail in tails:
                    path = ntpath.join(root, tail) if root else ""
                    if path and is_file(path):
                        return kind, path
        return None
    for kind, names in UNIX_NAMES:
        for name in names:
            path = which(name)
            if path:
                return kind, path
    return None


def app_command(exe: str, url: str, profile: Path, first_time: bool) -> list[str]:
    """The command line for her app window. --window-size only the first time, so the size he picks
    afterwards (which the browser keeps in her profile) wins from then on."""
    cmd = [exe, f"--app={url}", f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check"]
    if first_time:
        cmd.append(f"--window-size={FIRST_SIZE[0]},{FIRST_SIZE[1]}")
    return cmd


def _popen(cmd: list[str]):
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    env = {k: v for k, v in os.environ.items() if k != "STELLA_ENGINE_TOKEN"}   # never handed on
    return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            close_fds=True, creationflags=flags, env=env)


def open_page(url: str, how: str, data_dir: Path | str | None, *, log=print,
              find=find_browser, popen=_popen, browser_open=webbrowser.open) -> str:
    """Open her page the way `how` says. Returns what actually happened: "window", "browser" or "none".
    A window that can't be opened falls back to a browser tab (and says why, once)."""
    if how == "none":
        return "none"
    if how == "window":
        found = find()
        if found is None:
            log("[web] no Microsoft Edge or Google Chrome found for her app window, so her page opens "
                "in your browser instead")
        else:
            kind, exe = found
            base = Path(data_dir) if data_dir is not None else Path.cwd()
            profile = base / PROFILE
            first = not profile.exists()
            try:
                profile.mkdir(parents=True, exist_ok=True)
                popen(app_command(exe, url, profile, first))
                return "window"
            except OSError as e:
                log(f"[web] couldn't open her app window with {kind} ({e}), so her page opens in your browser")
    try:
        browser_open(url)
    except Exception as e:  # noqa: BLE001  no browser at all: the boot line still shows the address
        log(f"[web] couldn't open a browser ({e}). Open {url} yourself.")
        return "none"
    return "browser"
