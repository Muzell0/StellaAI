"""Where her data lives (stella/paths.py): %APPDATA%\\Stella on Windows, data/ elsewhere, STELLA_DATA_DIR
over both, and the one-time copy from the old data/ folder (copied, never moved; safe if cut off)."""

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stella import paths  # noqa: E402


def fill(folder: Path) -> None:
    (folder / "chats").mkdir(parents=True)
    (folder / "chats" / "c1.json").write_text('{"title": "hi"}', encoding="utf-8")
    (folder / "facts.md").write_text("- lifts on Mondays\n", encoding="utf-8")
    (folder / "settings.json").write_text('{"brain": "qwen3:8b"}', encoding="utf-8")


def tree(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


# ---------------------------------------------------------------------- where

def test_windows_uses_appdata(tmp_path):
    env = {"APPDATA": str(tmp_path / "Roaming")}
    assert paths.data_dir(env, platform="win32") == tmp_path / "Roaming" / "Stella"


def test_elsewhere_keeps_the_repo_folder(tmp_path):
    assert paths.data_dir({"APPDATA": str(tmp_path)}, platform="linux") == ROOT / "data"
    assert paths.data_dir({}, platform="darwin") == ROOT / "data"
    assert paths.data_dir({}, platform="win32") == ROOT / "data"      # no APPDATA at all: the old place


def test_override_wins_everywhere(tmp_path):
    env = {"APPDATA": str(tmp_path / "Roaming"), paths.ENV: str(tmp_path / "mine")}
    assert paths.data_dir(env, platform="win32") == tmp_path / "mine"
    assert paths.data_dir(env, platform="linux") == tmp_path / "mine"
    assert paths.data_dir({paths.ENV: "   "}, platform="linux") == ROOT / "data"    # blank is ignored


def test_prepare_with_override_makes_the_folder_and_copies_nothing(tmp_path):
    old = tmp_path / "old"
    fill(old)
    got = paths.prepare(log=lambda m: None, env={paths.ENV: str(tmp_path / "mine")}, platform="win32", old=old)
    assert got == tmp_path / "mine" and got.is_dir() and list(got.iterdir()) == []
    assert paths.current() == got


# ---------------------------------------------------------------------- the one-time copy

@pytest.fixture
def win(tmp_path):
    old = tmp_path / "app" / "data"
    env = {"APPDATA": str(tmp_path / "Roaming")}
    new = tmp_path / "Roaming" / "Stella"
    lines = []

    def run():
        return paths.prepare(log=lines.append, env=env, platform="win32", old=old)
    return old, new, run, lines


def test_first_run_copies_and_leaves_the_old_folder(win):
    old, new, run, lines = win
    fill(old)
    before = tree(old)
    assert run() == new
    assert tree(old) == before                                    # untouched: the backup
    copied = tree(new)
    copied.pop(paths.MARKER)
    assert copied == before                                       # everything came over
    assert len(lines) == 1 and str(new) in lines[0] and "backup" in lines[0]
    assert paths.current() == new


def test_copy_happens_once(win):
    old, new, run, lines = win
    fill(old)
    run()
    (new / "facts.md").write_text("- new fact\n", encoding="utf-8")       # she keeps working in the new place
    (old / "facts.md").write_text("- stale edit in the old place\n", encoding="utf-8")
    assert run() == new
    assert (new / "facts.md").read_text(encoding="utf-8") == "- new fact\n"    # never copied over again
    assert len(lines) == 1


def test_nothing_to_copy(win):
    old, new, run, lines = win
    assert run() == new and (new / paths.MARKER).exists()
    assert lines == []
    old.mkdir(parents=True)
    assert run() == new and lines == []


def test_folder_the_setup_already_made_is_filled_not_replaced(win):
    """The setup writes its log to %APPDATA%\\Stella before she ever runs."""
    old, new, run, lines = win
    fill(old)
    new.mkdir(parents=True)
    (new / "setup.log").write_text("setup was here", encoding="utf-8")
    (new / "facts.md").write_text("- already here\n", encoding="utf-8")
    run()
    assert (new / "setup.log").read_text(encoding="utf-8") == "setup was here"
    assert (new / "facts.md").read_text(encoding="utf-8") == "- already here\n"   # never overwritten
    assert (new / "chats" / "c1.json").exists() and (new / "settings.json").exists()
    assert not new.with_name(new.name + paths.COPYING).exists()


def test_interrupted_copy_never_looks_like_the_real_folder(win, monkeypatch):
    old, new, run, lines = win
    fill(old)
    real_copytree = shutil.copytree

    def half_copy(src, dst, **kw):
        Path(dst).mkdir(parents=True)
        (Path(dst) / "facts.md").write_text("- half", encoding="utf-8")
        raise OSError("the PC went to sleep")
    monkeypatch.setattr(paths.shutil, "copytree", half_copy)
    got = run()
    assert got == old                                  # this time: the old folder, as before
    assert not new.exists()                            # no half folder in the real place
    assert any("couldn't set up" in line for line in lines)
    monkeypatch.setattr(paths.shutil, "copytree", real_copytree)
    assert run() == new                                # next start: the leftover is cleaned up and it copies
    copied = tree(new)
    copied.pop(paths.MARKER)
    assert copied == tree(old)
    assert not new.with_name(new.name + paths.COPYING).exists()


def test_cut_off_after_the_rename_finishes_next_time(win, monkeypatch):
    """Renamed into place but the marker never got written: the next start finishes without harm."""
    old, new, run, lines = win
    fill(old)
    real_marker = paths._write_marker
    monkeypatch.setattr(paths, "_write_marker", lambda *a: (_ for _ in ()).throw(OSError("power cut")))
    run()
    assert new.exists() and not (new / paths.MARKER).exists()
    monkeypatch.setattr(paths, "_write_marker", real_marker)
    (new / "facts.md").write_text("- edited after\n", encoding="utf-8")
    assert run() == new and (new / paths.MARKER).exists()
    assert (new / "facts.md").read_text(encoding="utf-8") == "- edited after\n"   # not copied over


def test_another_copys_folder_is_mentioned_not_copied(win, tmp_path):
    old, new, run, lines = win
    fill(old)
    run()
    other = tmp_path / "dev" / "data"
    fill(other)
    got = paths.prepare(log=lines.append, env={"APPDATA": str(tmp_path / "Roaming")}, platform="win32", old=other)
    assert got == new
    assert "wasn't copied" in lines[-1] and str(other) in lines[-1]


def test_main_and_the_tools_use_the_one_function():
    """No part of her still writes to the app folder's data/ directly."""
    text = (ROOT / "main.py").read_text(encoding="utf-8")
    assert 'ROOT / "data"' not in text and "paths.prepare(" in text
    for f in list((ROOT / "stella").rglob("*.py")) + list((ROOT / "scripts").glob("*.py")):
        if f.name == "paths.py":
            continue
        assert 'ROOT / "data"' not in f.read_text(encoding="utf-8"), f
