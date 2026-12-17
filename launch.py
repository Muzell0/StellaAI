"""What Stella.exe runs (the installed copy): update, then start her.

  1. Update from GitHub (updater.py). If the code changed, start over in the new code.
  2. If requirements.txt changed, install the new packages in a window you can watch.
  3. Run main.py in this console, passing along anything else (like --no-browser).

  --no-update   don't pull from GitHub
Standard library only until main.py starts, so it works even when packages are missing.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import updater

ROOT = Path(__file__).resolve().parent


def main(argv: list[str]) -> int:
    args = [a for a in argv if a not in ("--no-update", "--updated")]
    print("  Stella: checking for updates...", flush=True)
    if "--no-update" not in argv and "--updated" not in argv and updater.update(lambda m: print("  " + m)):
        # New code: run the new launch.py, so a changed updater or launcher is used right away.
        return subprocess.call([sys.executable, str(ROOT / "launch.py"), "--updated", *args], cwd=str(ROOT))
    if not updater.deps_ok():
        print("  Stella: installing new packages...", flush=True)
        if not updater.install_deps(visible=False):
            print("\n  Installing Stella's packages failed. Check the internet connection, then open her again.")
            input("  Press Enter to close.")
            return 1
    code = subprocess.call([sys.executable, str(ROOT / "main.py"), *args], cwd=str(ROOT))
    if code != 0:
        print(f"\n  Stella stopped with an error (code {code}). The messages above say what went wrong.")
        input("  Press Enter to close.")
    return code


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:   # Ctrl+C reaches this window too: Stella already said goodbye
        sys.exit(0)
