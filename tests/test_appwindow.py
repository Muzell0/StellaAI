"""Her own app window (stella/appwindow.py): finding Edge or Chrome, the app-mode command line, and the
fallbacks. Nothing here starts a real browser."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stella import appwindow  # noqa: E402

URL = "http://127.0.0.1:8766/"
PF86 = r"C:\Program Files (x86)"
EDGE = PF86 + r"\Microsoft\Edge\Application\msedge.exe"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
ENV = {"ProgramFiles(x86)": PF86, "ProgramFiles": r"C:\Program Files", "LOCALAPPDATA": r"C:\Users\a\AppData\Local"}


def win_find(files=(), reg=None):
    files = set(files)
    return lambda: appwindow.find_browser(ENV, platform="win32", registry=lambda exe: (reg or {}).get(exe),
                                          is_file=lambda p: p in files)


# ---------------------------------------------------------------------- how she opens

def test_open_as_defaults():
    assert appwindow.open_as({}, platform="win32") == "window"
    assert appwindow.open_as(None, platform="linux") == "browser"
    assert appwindow.open_as({"open_as": "auto"}, platform="darwin") == "browser"
    for how in ("window", "browser", "none"):
        assert appwindow.open_as({"open_as": how}, platform="win32") == how
        assert appwindow.open_as({"open_as": how.upper()}, platform="linux") == how
    assert appwindow.open_as({"open_browser": False}, platform="win32") == "none"      # the old setting
    assert appwindow.open_as({"open_as": "window", "open_browser": False}, platform="win32") == "window"
    assert appwindow.open_as({"open_as": "sideways"}, platform="win32") == "window"    # unknown: auto


# ---------------------------------------------------------------------- finding the browser

def test_edge_from_the_registry_first():
    reg = {"msedge.exe": r"D:\Edge\msedge.exe", "chrome.exe": CHROME}
    assert win_find({r"D:\Edge\msedge.exe", CHROME}, reg)() == ("edge", r"D:\Edge\msedge.exe")


def test_edge_from_the_usual_folder():
    assert win_find({EDGE, CHROME})() == ("edge", EDGE)
    local = ENV["LOCALAPPDATA"] + r"\Microsoft\Edge\Application\msedge.exe"    # a per-user install
    assert win_find({local})() == ("edge", local)


def test_registry_entry_that_points_nowhere_is_skipped():
    found = win_find({CHROME}, {"msedge.exe": r"D:\gone\msedge.exe"})()
    assert found[0] == "chrome"


def test_chrome_when_there_is_no_edge():
    assert win_find({CHROME}, {"chrome.exe": CHROME})() == ("chrome", CHROME)


def test_neither():
    assert win_find()() is None


def test_other_systems_use_the_path():
    names = {"google-chrome": "/usr/bin/google-chrome"}
    assert appwindow.find_browser({}, platform="linux", which=names.get) == ("chrome", "/usr/bin/google-chrome")
    assert appwindow.find_browser({}, platform="linux", which=lambda n: None) is None


# ---------------------------------------------------------------------- the command line

def test_app_command_first_time(tmp_path):
    cmd = appwindow.app_command(EDGE, URL, tmp_path / "app-window", first_time=True)
    assert cmd[0] == EDGE
    assert f"--app={URL}" in cmd
    assert f"--user-data-dir={tmp_path / 'app-window'}" in cmd         # her own profile, not his browser's
    assert "--no-first-run" in cmd and any(a.startswith("--window-size=") for a in cmd)


def test_app_command_later_keeps_his_size(tmp_path):
    cmd = appwindow.app_command(EDGE, URL, tmp_path / "app-window", first_time=False)
    assert not any(a.startswith("--window-size=") for a in cmd)


def test_open_in_a_window(tmp_path):
    ran, tabs = [], []
    got = appwindow.open_page(URL, "window", tmp_path, find=lambda: ("edge", EDGE), popen=ran.append,
                              browser_open=tabs.append, log=lambda m: None)
    assert got == "window" and tabs == []
    assert ran[0][0] == EDGE and f"--app={URL}" in ran[0]
    assert (tmp_path / appwindow.PROFILE).is_dir()
    assert any(a.startswith("--window-size=") for a in ran[0])         # first time
    appwindow.open_page(URL, "window", tmp_path, find=lambda: ("edge", EDGE), popen=ran.append,
                        browser_open=tabs.append, log=lambda m: None)
    assert not any(a.startswith("--window-size=") for a in ran[1])     # the browser remembers now


def test_no_browser_found_falls_back_to_a_tab(tmp_path):
    tabs, lines = [], []
    got = appwindow.open_page(URL, "window", tmp_path, find=lambda: None, popen=lambda c: 1 / 0,
                              browser_open=tabs.append, log=lines.append)
    assert got == "browser" and tabs == [URL] and "Edge" in lines[0]


def test_window_that_wont_start_falls_back_to_a_tab(tmp_path):
    tabs, lines = [], []

    def broken(cmd):
        raise OSError("access denied")
    got = appwindow.open_page(URL, "window", tmp_path, find=lambda: ("chrome", CHROME), popen=broken,
                              browser_open=tabs.append, log=lines.append)
    assert got == "browser" and tabs == [URL] and "access denied" in lines[0]


def test_browser_and_none(tmp_path):
    tabs = []
    assert appwindow.open_page(URL, "browser", tmp_path, find=lambda: 1 / 0, popen=lambda c: 1 / 0,
                               browser_open=tabs.append) == "browser"
    assert tabs == [URL]
    assert appwindow.open_page(URL, "none", tmp_path, find=lambda: 1 / 0, popen=lambda c: 1 / 0,
                               browser_open=lambda u: 1 / 0) == "none"


def test_no_browser_at_all(tmp_path):
    lines = []

    def nothing(url):
        raise RuntimeError("no browser")
    assert appwindow.open_page(URL, "browser", tmp_path, browser_open=nothing, log=lines.append) == "none"
    assert URL in lines[0]


def test_the_window_never_gets_the_engine_key(monkeypatch):
    seen = {}

    class FakePopen:
        def __init__(self, cmd, **kw):
            seen.update(kw)
    monkeypatch.setenv("STELLA_ENGINE_TOKEN", "secret-key-1234567890")
    monkeypatch.setattr(appwindow.subprocess, "Popen", FakePopen)
    appwindow._popen(["browser", "--app=" + URL])
    assert "STELLA_ENGINE_TOKEN" not in seen["env"]
