"""What Stella.exe runs (the installed copy): update, then start her.

  1. Update from GitHub (updater.py). If the code changed, start over in the new code.
  2. If requirements.txt changed, install the new packages in a window you can watch.
  3. Run main.py in this console, passing along anything else (like --no-browser).
     If she exits asking to restart (the tray icon's Restart), go back to 1.

  --no-update   don't pull from GitHub (what a hub passes when it starts her, so it decides when code changes)
  --engine      passed on to main.py (no window, no console input); here it also means nobody can press
                Enter in a console, so errors are only printed (and logged by main.py), never waited on
If a copy of her is already running on this PC, the update is skipped (it would change the code under
the running copy) and main.py just shows that copy.
Standard library only until main.py starts, so it works even when packages are missing.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import updater

ROOT = Path(__file__).resolve().parent
RESTART_CODE = 75   # main.py exits with this to be started again (must match main.py)


def show_console() -> None:
    """Bring this console window back if the tray icon hid it, so an error here can be read."""
    if os.name != "nt":
        return
    try:
        import ctypes
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 5)   # SW_SHOW
    except Exception:  # noqa: BLE001
        pass


def already_running() -> bool:
    """A copy of her answers her ping on this PC (stella/standard.py). Never raises."""
    try:
        from stella import standard
        return standard.running(standard.configured_port()) is not None
    except Exception:  # noqa: BLE001
        return False


def pause_to_read(engine: bool) -> None:
    """Keep an error on screen until Enter, when there's a console to read it in."""
    if engine:
        return
    show_console()
    try:
        input("  Press Enter to close.")
    except (EOFError, RuntimeError):   # no console after all
        pass


def main(argv: list[str]) -> int:
    args = [a for a in argv if a not in ("--no-update", "--updated")]
    engine = "--engine" in argv
    check = "--no-update" not in argv and "--updated" not in argv
    if check and already_running():
        print("  Stella: she's already running, so no update check this time.", flush=True)
        check = False
    env = dict(os.environ, STELLA_LAUNCHER="1")   # main.py: leave restarting to this loop
    while True:
        if check:
            print("  Stella: checking for updates...", flush=True)
            if updater.update(lambda m: print("  " + m)):
                # New code: run the new launch.py, so a changed updater or launcher is used right away.
                return subprocess.call([sys.executable, str(ROOT / "launch.py"), "--updated", *args], cwd=str(ROOT))
        if not updater.deps_ok():
            print("  Stella: installing new packages...", flush=True)
            if not updater.install_deps(visible=False, hidden=engine):
                print("\n  Installing Stella's packages failed. Check the internet connection, then open her again.")
                pause_to_read(engine)
                return 1
        code = subprocess.call([sys.executable, str(ROOT / "main.py"), *args], cwd=str(ROOT), env=env)
        if code != RESTART_CODE:
            break
        # The tray icon's Restart: start her again, fetching any update first (a restart is a good
        # moment for one). Her page is already open and reconnects by itself, so no new browser tab.
        print("\n  Stella: restarting...", flush=True)
        check = "--no-update" not in argv
        if "--no-browser" not in args:
            args.append("--no-browser")
    if code != 0:
        print(f"\n  Stella stopped with an error (code {code}). The messages above say what went wrong.")
        pause_to_read(engine)
    return code


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:   # Ctrl+C reaches this window too: Stella already said goodbye
        sys.exit(0)
