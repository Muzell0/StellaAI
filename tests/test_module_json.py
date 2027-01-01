"""module.json: the manifest a hub on this PC reads to install, start, check and stop her. These are the
hub's own checks (it refuses a manifest that fails any of them), plus checks that every path in it points
at something real: a file in this repo, or where the setup (installer/stella.iss) puts it."""

import json
import ntpath
import re
import struct
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stella import standard  # noqa: E402

FILE = ROOT / "module.json"
ROOTS = ("%LOCALAPPDATA%", "%APPDATA%", "%PROGRAMFILES%")
MAX_TEXT = 300          # no field in a manifest needs more


@pytest.fixture(scope="module")
def m():
    return json.loads(FILE.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------- the hub's checks

def test_plain_json_under_16_kb():
    raw = FILE.read_bytes()
    assert len(raw) < 16 * 1024
    raw.decode("utf-8")                                   # plain UTF-8, no BOM
    assert not raw.startswith(b"\xef\xbb\xbf")
    json.loads(raw)


SHAPE = {
    "manifest": int, "id": str, "name": str, "summary": str, "icon": str, "section": str, "kind": str,
    "update": str, "release": dict, "install": dict, "start": dict, "open": dict, "url": str, "api": dict,
    "gpu": bool, "data": list,
}
NESTED = {
    "release": {"tag": str, "setup": str, "installer": str},
    "install": {"dirs": list, "marker": str, "uninstallName": str},
    "start": {"program": str, "args": list, "timeoutSec": int},
    "open": {"program": str, "args": list},
    "api": {"ping": str, "app": str, "quit": str, "tokenHeader": str, "tokenEnv": str},
}


def test_every_field_is_there_with_the_right_type(m):
    for key, kind in SHAPE.items():
        assert key in m, key
        assert isinstance(m[key], kind) and not (kind is int and isinstance(m[key], bool)), key
    for section, fields in NESTED.items():
        for key, kind in fields.items():
            assert key in m[section], f"{section}.{key}"
            value = m[section][key]
            assert isinstance(value, kind) and not (kind is int and isinstance(value, bool)), f"{section}.{key}"
    for key in ("dirs",):
        assert m["install"][key] and all(isinstance(d, str) and d for d in m["install"][key])
    for part in ("start", "open"):
        assert all(isinstance(a, str) for a in m[part]["args"])
    assert m["data"] and all(isinstance(d, str) and d for d in m["data"])


def test_no_field_too_long(m):
    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                yield from walk(x)
        elif isinstance(v, list):
            for x in v:
                yield from walk(x)
        elif isinstance(v, str):
            yield v
    for text in walk(m):
        assert 0 < len(text) <= MAX_TEXT, text
    assert "\n" not in m["summary"] and len(m["summary"]) <= 120       # one line


def test_the_fixed_values(m):
    assert m["manifest"] == 1
    assert m["id"] == "stella" and m["name"] == "Stella"
    assert m["section"] == "ai" and m["kind"] == "service" and m["update"] == "git"
    assert m["release"] == {"tag": "latest", "setup": "Stella-Setup.exe", "installer": "inno"}
    assert m["gpu"] is True
    assert m["data"] == ["%APPDATA%\\Stella"]
    assert m["api"] == {"ping": "/api/ping", "app": standard.APP_ID, "quit": "/api/quit",
                        "tokenHeader": standard.TOKEN_HEADER, "tokenEnv": standard.TOKEN_ENV}
    assert m["start"]["args"][-2:] == ["--engine", "--no-update"]
    assert 30 <= m["start"]["timeoutSec"] <= 600


def test_no_version_and_no_secrets(m):
    text = FILE.read_text(encoding="utf-8")
    assert "version" not in m and '"version"' not in text
    lowered = {k.lower() for k in m}
    assert not lowered & {"token", "secret", "password", "key"}
    # nothing that looks like a key: a long run of letters and digits with no spaces
    assert not re.search(r"[A-Za-z0-9_\-]{32,}", text)


def test_url_is_on_this_pc(m):
    parts = urlsplit(m["url"])
    assert parts.scheme == "http" and parts.hostname == "127.0.0.1"
    assert parts.port == standard.DEFAULT_PORT == 8766
    assert parts.path == "/" and not parts.query and not parts.fragment and not parts.username


def _relative_inside(program: str) -> bool:
    """What the hub accepts: not a full path, no .., and it stays inside the install folder."""
    if not program or ntpath.isabs(program) or ntpath.splitdrive(program)[0] or program.startswith(("\\", "/")):
        return False
    if "%" in program or ":" in program:
        return False
    parts = re.split(r"[\\/]", program)
    return ".." not in parts and "." != parts[0] and all(parts)


@pytest.mark.parametrize("bad", ["C:\\Stella\\Stella.exe", "\\Stella.exe", "/usr/bin/python", "..\\x.exe",
                                 "a\\..\\..\\x.exe", "%APPDATA%\\x.exe", "", "a\\\\b.exe", "D:x.exe"])
def test_the_program_check_itself_refuses_bad_paths(bad):
    assert not _relative_inside(bad)


def test_programs_are_relative_and_stay_inside(m):
    assert _relative_inside(m["start"]["program"])
    assert _relative_inside(m["open"]["program"])
    for arg in m["start"]["args"] + m["open"]["args"]:
        assert ".." not in re.split(r"[\\/]+", arg)


def test_dirs_are_under_the_allowed_roots(m):
    for d in m["install"]["dirs"] + m["data"]:
        root, _, rest = d.partition("\\")
        assert root in ROOTS, d
        assert ".." not in rest.split("\\") and "/" not in d


# ---------------------------------------------------------------------- it points at real things

def _png_size(path: Path) -> tuple[int, int]:
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR", "not a PNG"
    return struct.unpack(">II", head[16:24])


def test_icon_is_a_png_of_64_px_or_more(m):
    icon = ROOT / m["icon"]
    assert icon.is_file() and not Path(m["icon"]).is_absolute() and ".." not in m["icon"]
    w, h = _png_size(icon)
    assert w >= 64 and h >= 64


def test_marker_and_programs_are_where_the_setup_puts_them(m):
    """The setup clones this repo into the install folder and makes .venv there (installer/setup-steps.ps1)."""
    iss = (ROOT / "installer" / "stella.iss").read_text(encoding="utf-8")
    steps = (ROOT / "installer" / "setup-steps.ps1").read_text(encoding="utf-8")
    assert (ROOT / m["install"]["marker"].replace("\\", "/")).is_file()
    assert (ROOT / m["open"]["program"].replace("\\", "/")).is_file()          # Stella.exe, in the repo
    assert m["start"]["program"].lower() == ".venv\\scripts\\pythonw.exe"       # her own Python, no console
    assert ".venv\\Scripts\\python.exe" in steps and '"-m", "venv"' in steps    # the setup makes that venv
    assert (ROOT / m["start"]["args"][0]).is_file()                             # launch.py
    assert "DefaultDirName={userpf}\\Stella" in iss                              # %LOCALAPPDATA%\Programs\Stella
    assert m["install"]["dirs"][0] == "%LOCALAPPDATA%\\Programs\\Stella"
    assert f"UninstallDisplayName={m['install']['uninstallName']}" in iss
    assert f"OutputBaseFilename={Path(m['release']['setup']).stem}" in iss
    workflow = (ROOT / ".github" / "workflows" / "setup.yml").read_text(encoding="utf-8")
    assert f"gh release create {m['release']['tag']} dist/{m['release']['setup']}" in workflow


def test_launch_passes_engine_on_and_takes_no_update():
    text = (ROOT / "launch.py").read_text(encoding="utf-8")
    assert '"--no-update"' in text and "--engine" in text
