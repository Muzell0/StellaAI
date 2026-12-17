"""Stella.exe's side: launch.py (update, then start her) and updater.py (only ever a clean copy of main)."""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import launch  # noqa: E402
import updater  # noqa: E402


def _fake_run(monkeypatch, changed=False, deps=True):
    calls = []
    monkeypatch.setattr(updater, "update", lambda log=print: calls.append("update") or changed)
    monkeypatch.setattr(updater, "deps_ok", lambda: deps)
    monkeypatch.setattr(updater, "install_deps", lambda visible=True: calls.append("deps") or True)
    monkeypatch.setattr(launch.subprocess, "call", lambda cmd, cwd=None: calls.append(cmd[1:]) or 0)
    return calls


def test_starts_main_with_the_args(monkeypatch):
    calls = _fake_run(monkeypatch)
    assert launch.main(["--no-browser"]) == 0
    assert calls[0] == "update"
    assert calls[1] == [str(launch.ROOT / "main.py"), "--no-browser"]


def test_no_update_skips_the_update(monkeypatch):
    calls = _fake_run(monkeypatch)
    launch.main(["--no-update"])
    assert "update" not in calls
    assert calls[-1] == [str(launch.ROOT / "main.py")]      # --no-update isn't passed on to main.py


def test_new_code_restarts_into_the_new_launcher(monkeypatch):
    calls = _fake_run(monkeypatch, changed=True)
    launch.main(["--no-browser"])
    assert calls[-1] == [str(launch.ROOT / "launch.py"), "--updated", "--no-browser"]


def test_changed_requirements_install_first(monkeypatch):
    calls = _fake_run(monkeypatch, deps=False)
    launch.main(["--updated"])
    assert calls == ["deps", [str(launch.ROOT / "main.py")]]


def _git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


def test_updater_leaves_a_dev_copy_alone(tmp_path, monkeypatch):
    """On another branch, or with changes, it never fetches or resets (that would wipe work in progress)."""
    _git(tmp_path, "init", "-q", "-b", "my-feature")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x")
    monkeypatch.setattr(updater, "ROOT", tmp_path)
    said = []
    assert updater.update(said.append) is False
    assert "not a clean main" in said[0]
