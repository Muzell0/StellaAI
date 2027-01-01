"""Stella.exe's side: launch.py (update, then start her) and updater.py (only ever a clean copy of main)."""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import launch  # noqa: E402
import updater  # noqa: E402


def _fake_run(monkeypatch, changed=False, deps=True, codes=(0,)):
    calls = []
    codes = list(codes)
    monkeypatch.setattr(updater, "update", lambda log=print: calls.append("update") or changed)
    monkeypatch.setattr(updater, "deps_ok", lambda: deps)
    monkeypatch.setattr(updater, "install_deps", lambda visible=True, hidden=False: calls.append("deps") or True)
    monkeypatch.setattr(launch, "already_running", lambda: False)
    monkeypatch.setattr(launch.subprocess, "call",
                        lambda cmd, cwd=None, env=None: calls.append(cmd[1:]) or (codes.pop(0) if codes else 0))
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


def test_restart_code_starts_her_again_without_a_new_browser_tab(monkeypatch):
    """The tray icon's Restart: main.py exits with RESTART_CODE and launch.py runs it again."""
    calls = _fake_run(monkeypatch, codes=(launch.RESTART_CODE, launch.RESTART_CODE, 0))
    assert launch.main(["--no-update"]) == 0
    main_py = str(launch.ROOT / "main.py")
    assert calls == [[main_py], [main_py, "--no-browser"], [main_py, "--no-browser"]]


def test_restart_checks_for_updates_again(monkeypatch):
    calls = _fake_run(monkeypatch, codes=(launch.RESTART_CODE, 0))
    launch.main([])
    main_py = str(launch.ROOT / "main.py")
    assert calls == ["update", [main_py], "update", [main_py, "--no-browser"]]


def test_main_knows_launch_restarts_it(monkeypatch):
    seen = {}

    def call(cmd, cwd=None, env=None):
        seen.update(env or {})
        return 0
    monkeypatch.setattr(updater, "deps_ok", lambda: True)
    monkeypatch.setattr(launch.subprocess, "call", call)
    launch.main(["--no-update"])
    assert seen.get("STELLA_LAUNCHER") == "1"     # so main.py leaves restarting to launch.py


def test_restart_code_matches_main():
    text = (launch.ROOT / "main.py").read_text(encoding="utf-8")
    assert f"RESTART_CODE = {launch.RESTART_CODE}" in text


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


def test_engine_mode_never_waits_on_a_console(monkeypatch):
    """Started by a hub with no console: an error is printed (and logged by main.py), never waited on."""
    calls = _fake_run(monkeypatch, codes=(3,))
    monkeypatch.setattr("builtins.input", lambda *a: (_ for _ in ()).throw(AssertionError("input() called")))
    assert launch.main(["--engine", "--no-update"]) == 3
    assert calls == [[str(launch.ROOT / "main.py"), "--engine"]]     # --engine goes on to main.py


def test_engine_mode_installs_packages_without_a_window(monkeypatch):
    seen = {}
    _fake_run(monkeypatch, deps=False)
    monkeypatch.setattr(updater, "install_deps", lambda visible=True, hidden=False: seen.update(hidden=hidden) or True)
    launch.main(["--engine", "--no-update"])
    assert seen == {"hidden": True}
    launch.main(["--no-update"])
    assert seen == {"hidden": False}


def test_a_console_error_still_waits_for_enter(monkeypatch):
    _fake_run(monkeypatch, codes=(3,))
    asked = []
    monkeypatch.setattr("builtins.input", lambda *a: asked.append(a) or "")
    assert launch.main(["--no-update"]) == 3
    assert len(asked) == 1


def test_no_update_while_a_copy_is_already_running(monkeypatch):
    """Updating would change the code under the running copy; main.py just shows that copy instead."""
    calls = _fake_run(monkeypatch)
    monkeypatch.setattr(launch, "already_running", lambda: True)
    launch.main([])
    assert "update" not in calls and calls[-1] == [str(launch.ROOT / "main.py")]


def test_already_running_asks_her_ping(monkeypatch):
    from stella import standard
    monkeypatch.setattr(standard, "configured_port", lambda config=None: 12345)
    monkeypatch.setattr(standard, "running", lambda port, timeout=0.8: {"app": "stella"} if port == 12345 else None)
    assert launch.already_running() is True
    monkeypatch.setattr(standard, "running", lambda port, timeout=0.8: None)
    assert launch.already_running() is False
