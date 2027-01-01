"""Where her private files live: chats, the conversation log, facts, alarms, settings.json, attached
files, the embeddings cache, screenshots, logs.

    Windows           %APPDATA%\\Stella   (never the app folder: updates, rollbacks and uninstalling
                                          can't touch it)
    Linux and macOS   the repo's data/ folder, as before
    STELLA_DATA_DIR   overrides both (the tests use it for throwaway folders)

The first time she starts on Windows with the new folder, whatever is in the old data/ folder is
COPIED over (never moved or deleted: the old folder stays as a backup). The copy goes to a temporary
folder first and is renamed into place, so a copy that's cut off halfway never looks like the real thing.
A marker file (.stella-data) records that the copy is done, so it happens once.

Standard library only.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV = "STELLA_DATA_DIR"
MARKER = ".stella-data"      # in the data folder: set up (and the old data copied, if there was any)
COPYING = ".copying"         # suffix of the temporary folder a copy goes to first
_current: Path | None = None  # what prepare() settled on this run


def repo_data() -> Path:
    """The old place: data/ in the app folder. Still the data folder off Windows."""
    return ROOT / "data"


def data_dir(env=None, platform: str | None = None) -> Path:
    """Where her data lives (see the top of this file). Doesn't create anything."""
    env = os.environ if env is None else env
    override = str(env.get(ENV, "") or "").strip()
    if override:
        return Path(os.path.expanduser(os.path.expandvars(override)))
    if (platform or sys.platform) == "win32" and str(env.get("APPDATA", "") or "").strip():
        return Path(env["APPDATA"]) / "Stella"
    return repo_data()


def current() -> Path:
    """Her data folder for this run: what prepare() set up, or where it would be. Use this everywhere
    instead of the app folder's data/."""
    return _current if _current is not None else data_dir()


def _settle(folder: Path) -> Path:
    global _current
    folder.mkdir(parents=True, exist_ok=True)
    _current = folder
    return folder


def _has_content(folder: Path) -> bool:
    try:
        return folder.is_dir() and any(folder.iterdir())
    except OSError:
        return False


def _read_marker(new: Path) -> dict | None:
    try:
        data = json.loads((new / MARKER).read_text(encoding="utf-8") or "{}")
    except (OSError, ValueError):
        return {} if (new / MARKER).exists() else None
    return data if isinstance(data, dict) else {}


def _write_marker(new: Path, copied_from: Path | None) -> None:
    new.mkdir(parents=True, exist_ok=True)
    body = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "copied_from": str(copied_from) if copied_from else ""}
    tmp = new / (MARKER + ".tmp")
    tmp.write_text(json.dumps(body), encoding="utf-8")
    os.replace(tmp, new / MARKER)


def migrate(old: Path, new: Path, log=print) -> str:
    """Copy old (the app folder's data/) into new, once. Returns what happened:
    "done" (already set up earlier), "fresh" (nothing to copy), or "copied".
    Never moves or deletes anything in old. Safe to call on every start."""
    old, new = Path(old), Path(new)
    if _read_marker(new) is not None:
        return "done"
    if old.resolve() == new.resolve() or not _has_content(old):
        _write_marker(new, None)
        return "fresh"
    tmp = new.with_name(new.name + COPYING)
    shutil.rmtree(tmp, ignore_errors=True)          # a copy cut off last time: start it again
    shutil.copytree(old, tmp)
    if not new.exists():
        os.replace(tmp, new)                        # all at once: the real folder is whole or absent
    else:
        # The setup may have made the folder already (its log lives there): move each copied item in,
        # never over something already there. Each move is one rename, so none is ever half there.
        for item in sorted(tmp.iterdir()):
            target = new / item.name
            if not target.exists():
                os.replace(item, target)
        shutil.rmtree(tmp, ignore_errors=True)
    _write_marker(new, old)
    log(f"[boot] data: your chats, memory and settings now live in {new}. "
        f"The old folder ({old}) was copied, not moved: it's left there as a backup.")
    return "copied"


def prepare(log=print, env=None, platform: str | None = None, old: Path | None = None) -> Path:
    """The data folder, made if needed, with the one-time copy from the old data/ folder done.
    Only the Windows folder gets the copy (STELLA_DATA_DIR and the repo folder are used as they are).
    If the copy fails (disk full, a locked file), she says so and keeps using the old folder this time."""
    env = os.environ if env is None else env
    old = repo_data() if old is None else Path(old)
    new = data_dir(env, platform)
    override = bool(str(env.get(ENV, "") or "").strip())
    if override or new.resolve() == old.resolve():
        return _settle(new)
    try:
        marker = _read_marker(new)
        if marker is None:
            migrate(old, new, log)
        elif _has_content(old) and marker.get("copied_from") and Path(marker["copied_from"]) != old:
            log(f"[boot] data: using {new}. This copy's old data folder ({old}) wasn't copied "
                "(another copy of Stella on this PC got there first); it's left as it is.")
        return _settle(new)
    except OSError as e:
        log(f"[boot] data: couldn't set up {new} ({e}). Using {old} this time.")
        return _settle(old)
