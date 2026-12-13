"""Tools and the brain's tool-calling loop. No real Ollama, apps, or browser needed."""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.brain import Brain  # noqa: E402
from stella.tools import ToolBox  # noqa: E402
from stella.tools import apps, media, timers  # noqa: E402


# ---------- toolbox ----------

def test_toolbox_schemas_and_groups():
    box = ToolBox({"groups": ["timers"]})
    names = {s["function"]["name"] for s in box.schemas()}
    assert names == {"set_timer", "list_timers", "cancel_timer", "get_time",
                     "set_alarm", "list_alarms", "cancel_alarm"}     # alarms live in the timers group
    assert ToolBox({"enabled": False}).schemas() == []


def test_toolbox_survives_bad_input():
    box = ToolBox()
    assert box.run("nope", {}).startswith("error")
    assert "error" in box.run("set_timer", {"minutes": 0})              # zero-length timer
    assert "error" not in box.run("list_timers", '{"junk": 1}')         # unknown args dropped, JSON string ok


# ---------- timers ----------

def test_timer_fires_and_announces():
    heard = []
    box = ToolBox({"groups": ["timers"]}, announce=heard.append)
    msg = box.run("set_timer", {"seconds": 0.2, "label": "Pizza timer"})
    assert msg.startswith("Timer set: 0 seconds (pizza)") or "pizza" in msg
    assert "pizza timer" in box.run("list_timers", {})
    time.sleep(0.5)
    assert heard == ["Your pizza timer is done."]
    assert box.run("list_timers", {}) == "No timers are running."


def test_cancel_timer_by_label_and_all():
    heard = []
    box = ToolBox({"groups": ["timers"]}, announce=heard.append)
    box.run("set_timer", {"minutes": 5, "label": "laundry"})
    box.run("set_timer", {"minutes": 10})
    assert "laundry" in box.run("cancel_timer", {"which": "laundry"})
    assert "10 minute" in box.run("list_timers", {})
    assert "Cancelled" in box.run("cancel_timer", {"which": "all"})
    assert box.run("list_timers", {}) == "No timers are running."
    assert heard == []


def test_speak_duration():
    assert timers.speak_duration(600) == "10 minutes"
    assert timers.speak_duration(3661) == "1 hour, 1 minute and 1 second"
    assert timers.speak_duration(90) == "1 minute and 30 seconds"


# ---------- apps and websites ----------

FAKE_APPS = {
    "Discord": "shell:AppsFolder\\discord",
    "Discord PTB": "shell:AppsFolder\\discordptb",
    "Spotify": "shell:AppsFolder\\spotify",
    "Roblox Studio": "C:\\links\\Roblox Studio.lnk",
    "Google Chrome": "C:\\links\\Google Chrome.lnk",
    "Steam": "C:\\links\\Steam.lnk",
}


def test_find_app_matching():
    assert apps.find_app("discord", FAKE_APPS)[0] == "Discord"           # exact beats "Discord PTB"
    assert apps.find_app("roblox studio", FAKE_APPS)[0] == "Roblox Studio"
    assert apps.find_app("chrome", FAKE_APPS)[0] == "Google Chrome"
    assert apps.find_app("spotfy", FAKE_APPS)[0] == "Spotify"             # Whisper typo
    assert apps.find_app("photoshop", FAKE_APPS) is None


def test_open_app_uses_aliases_and_list(monkeypatch):
    launched = []
    monkeypatch.setattr(apps, "_launch", launched.append)
    monkeypatch.setattr(apps, "IS_WINDOWS", True)
    monkeypatch.setattr(apps, "_start_apps", lambda: FAKE_APPS)
    box = ToolBox({"groups": ["apps"], "apps": {"my notes": "C:\\notes.txt"}})
    assert box.run("open_app", {"name": "My Notes"}) == "Opened My Notes."
    assert box.run("open_app", {"name": "roblox studio"}) == "Opened Roblox Studio."
    assert box.run("open_app", {"name": "photoshop"}).startswith("error")
    assert launched == ["C:\\notes.txt", "C:\\links\\Roblox Studio.lnk"]


def test_urls_are_safe():
    assert apps.to_url("youtube") == "https://www.youtube.com"
    assert apps.to_url("github.com/Muzell0") == "https://github.com/Muzell0"
    assert apps.to_url("https://example.com/x") == "https://example.com/x"
    assert apps.to_url("file:///C:/Windows/System32") is None
    assert apps.to_url("javascript:alert(1)") is None
    assert apps.to_url("best gaming mouse") is None


def test_open_website_and_search(monkeypatch):
    opened = []
    monkeypatch.setattr(apps.webbrowser, "open", opened.append)
    box = ToolBox({"groups": ["apps"]})
    box.run("open_website", {"site": "YouTube"})
    box.run("web_search", {"query": "rtx 4080 laptop temps"})
    assert opened == ["https://www.youtube.com", "https://www.google.com/search?q=rtx+4080+laptop+temps"]


# ---------- system + media ----------

def test_pc_stats_reports_basics():
    pytest.importorskip("psutil")
    out = ToolBox({"groups": ["system"]}).run("pc_stats", {})
    assert "CPU:" in out and "RAM:" in out and "Uptime:" in out


def test_media_volume_presses(monkeypatch):
    pressed = []
    monkeypatch.setattr(media.sys, "platform", "win32")
    monkeypatch.setattr(media, "press", lambda vk, times=1: pressed.append((vk, times)))
    box = ToolBox({"groups": ["media"]})
    assert box.run("media_control", {"action": "volume_down", "percent": 20}) == "Turned the volume down about 20%."
    assert box.run("media_control", {"action": "next"}) == "Skipped to the next track."
    assert pressed == [(0xAE, 10), (0xB0, 1)]


# ---------- the brain's tool loop ----------

ROUNDS = []


class ToolOllama(BaseHTTPRequestHandler):
    """Round 1: asks for set_timer. Round 2: answers in words, using the tool result."""

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ROUNDS.append(body)
        self.send_response(200)
        self.end_headers()
        last = body["messages"][-1]
        if last["role"] == "tool":
            chunks = [{"message": {"content": "Done. "}, "done": False},
                      {"message": {"content": "Ten minutes, starting now."}, "done": False}]
        else:
            chunks = [{"message": {"content": "", "tool_calls": [
                {"function": {"name": "set_timer", "arguments": {"minutes": 10, "label": "pizza"}}}]}, "done": False}]
        for c in chunks + [{"done": True, "prompt_eval_count": 1, "eval_count": 1}]:
            self.wfile.write((json.dumps(c) + "\n").encode())


def test_brain_runs_tool_and_speaks_result():
    srv = HTTPServer(("127.0.0.1", 0), ToolOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        ROUNDS.clear()
        box = ToolBox({"groups": ["timers"]}, announce=lambda t: None)
        brain = Brain({"base_url": f"http://127.0.0.1:{srv.server_port}/v1", "provider": "ollama"},
                      {"name": "Stella", "user_name": "Angelo"}, tools=box)
        said = "".join(brain.stream_reply("set a pizza timer for ten minutes"))
        assert said == "Done. Ten minutes, starting now."
        assert len(ROUNDS) == 2
        assert {t["function"]["name"] for t in ROUNDS[0]["tools"]} >= {"set_timer"}
        tool_msg = ROUNDS[1]["messages"][-1]
        assert tool_msg["role"] == "tool" and tool_msg["tool_name"] == "set_timer"
        assert "Timer set: 10 minutes (pizza)" in tool_msg["content"]
        assert brain.last_tool_calls[0][0] == "set_timer"
        # History keeps only the clean exchange, not the tool plumbing.
        assert brain.history[-1] == {"role": "assistant", "content": "Done. Ten minutes, starting now."}
        box.run("cancel_timer", {"which": "all"})
    finally:
        srv.shutdown()


# ---------- round 4 fixes ----------

def test_timer_label_never_holds_the_length():
    heard = []
    box = ToolBox({"groups": ["timers"]}, announce=heard.append)
    msg = box.run("set_timer", {"seconds": 0.1, "label": "30 seconds"})
    assert "(" not in msg                      # no "(30 seconds)" label
    time.sleep(0.3)
    assert heard == ["Your 0 seconds timer is done."] or heard[0].startswith("Your ")
    assert "30 seconds timer" not in heard[0]


def test_get_time_tool():
    out = ToolBox({"groups": ["timers"]}).run("get_time", {})
    assert out.startswith("Time: ") and (" AM." in out or " PM." in out)
    assert "Time: 0" not in out
    assert "only if he asked" in out          # the date is there, but marked as optional


def test_no_time_tag_when_clock_tool_exists():
    box = ToolBox({"groups": ["timers"]})
    brain = Brain({"base_url": "http://127.0.0.1:9/v1", "provider": "ollama"},
                  {"name": "Stella", "user_name": "Angelo"}, tools=box)
    msgs = brain._messages("how's my PC doing")
    assert msgs[-1] == {"role": "user", "content": "how's my PC doing"}
