"""Keeps Stella up to date. Standard library only, so it runs before anything else is installed.
Copied from Parallax (which copied it from Siphon).

On every launch:
  1. git fetch. If GitHub has newer code, jump to it (git reset --hard origin/main).
     Only files tracked in the repo change; her memory, your settings and .venv are never touched
     (data/, config.local.yaml, prompts/about_me.md and .env are all ignored by git).
  2. If requirements.txt changed since the last install, pip installs the new packages.

Only Stella.exe (launch.py) runs this. `python main.py` never updates, so a dev copy is safe either way,
and the update itself only ever resets a clean copy of main. `launch.py --no-update` (what a hub passes
when it starts her) skips it.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
HASH_FILE = VENV / "stella_requirements.sha1"
BRANCH = "main"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _git(*args, timeout=60) -> subprocess.CompletedProcess:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")  # never hang waiting for a password
    # utf-8 on purpose: Windows would decode git's output as cp1252 and crash on one emoji
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace",
                          timeout=timeout, creationflags=NO_WINDOW, env=env)


def is_repo() -> bool:
    return (ROOT / ".git").exists() and shutil.which("git") is not None


def version() -> str:
    if not is_repo():
        return "dev"
    try:
        r = _git("log", "-1", "--date=format-local:%Y-%m-%d %H:%M", "--format=%h %cd", timeout=10)
        return r.stdout.strip() or "dev"
    except Exception:  # noqa: BLE001
        return "dev"


def update(log=print) -> bool:
    """Returns True if the code changed (the caller should restart itself)."""
    if not is_repo():
        return False
    try:
        # Only ever reset a clean copy of main. A dev copy on another branch, or with unsaved changes,
        # is left alone, so opening Stella.exe from the dev folder can't wipe work in progress.
        branch = _git("rev-parse", "--abbrev-ref", "HEAD", timeout=10).stdout.strip()
        dirty = _git("status", "--porcelain", "--untracked-files=no", timeout=20).stdout.strip()
        if branch != BRANCH or dirty:
            log(f"Update check skipped: on {branch or '?'}{' with unsaved changes' if dirty else ''}, not a clean {BRANCH}")
            return False
        before = _git("rev-parse", "HEAD", timeout=10).stdout.strip()
        f = _git("fetch", "--quiet", "origin", BRANCH, timeout=45)
        if f.returncode != 0:
            log(f"Update check skipped: {f.stderr.strip()[:200]}")
            return False
        remote = _git("rev-parse", f"origin/{BRANCH}", timeout=10).stdout.strip()
        if not remote or remote == before:
            return False
        r = _git("reset", "--hard", f"origin/{BRANCH}", timeout=60)
        if r.returncode != 0:
            log(f"Update failed: {r.stderr.strip()[:200]}")
            return False
        log(f"Updated {before[:7]} -> {remote[:7]}")
        return True
    except Exception as e:  # noqa: BLE001  offline, git missing, etc. Just run what we have.
        log(f"Update check skipped: {e}")
        return False


def req_hash() -> str:
    h = hashlib.sha1()
    f = ROOT / "requirements.txt"
    if f.exists():
        h.update(f.read_bytes())
    return h.hexdigest()


def deps_ok() -> bool:
    try:
        return HASH_FILE.read_text().strip() == req_hash()
    except OSError:
        return False


def mark_installed() -> None:
    VENV.mkdir(exist_ok=True)
    HASH_FILE.write_text(req_hash())


def install_deps(visible: bool = True, hidden: bool = False) -> bool:
    """pip install in a console window you can watch. Returns True on success."""
    py = Path(sys.executable)
    if py.name.lower() == "pythonw.exe":  # use the console python so pip output is visible
        py = py.with_name("python.exe")
    args = [str(py), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(ROOT / "requirements.txt")]
    if os.name == "nt" and visible:
        pip = subprocess.list2cmdline(args)
        line = (f'cmd /s /c "title Stella: installing updates && echo Installing Stella updates... && '
                f'{pip} || (echo. & echo Install failed. & pause & exit /b 1)"')
        r = subprocess.run(line, cwd=str(ROOT), creationflags=subprocess.CREATE_NEW_CONSOLE)
    else:   # in this console; hidden: no console at all (engine mode), so pip mustn't pop a window up
        r = subprocess.run(args, cwd=str(ROOT), creationflags=NO_WINDOW if hidden else 0)
    if r.returncode == 0:
        mark_installed()
        return True
    return False


if __name__ == "__main__":
    if "--mark-installed" in sys.argv:
        mark_installed()
        print("ok")
    else:
        print("version:", version())
        print("changed:", update())
        print("deps ok:", deps_ok())
