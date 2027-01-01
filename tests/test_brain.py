"""Brain talks to Ollama's native API correctly. Uses a tiny fake Ollama server, no GPU needed."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.brain import Brain, format_stats  # noqa: E402

REQUESTS: list[dict] = []
REJECT_THINK = {"on": False}


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        REQUESTS.append(body)
        if REJECT_THINK["on"] and "think" in body:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error":"unknown field think"}')
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        for piece in ["<think>", "hmm</think>", "Four", "."]:
            line = {"message": {"role": "assistant", "content": piece}, "done": False}
            self.wfile.write((json.dumps(line) + "\n").encode())
        done = {"message": {"role": "assistant", "content": ""}, "done": True,
                "load_duration": 10_000_000, "prompt_eval_count": 400, "prompt_eval_duration": 80_000_000,
                "eval_count": 20, "eval_duration": 300_000_000}
        self.wfile.write((json.dumps(done) + "\n").encode())


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def make_brain(url):
    return Brain(
        {"base_url": url + "/v1", "provider": "ollama", "model": "qwen3:8b", "keep_alive": "30m"},
        {"name": "Stella", "user_name": "Sam"},
    )


def test_reply_streams_and_strips_think(server):
    REQUESTS.clear()
    brain = make_brain(server)
    assert "".join(brain.stream_reply("what's two plus two")) == "Four."
    assert brain.history[-1] == {"role": "assistant", "content": "Four."}


def test_thinking_off_and_model_kept_loaded(server):
    REQUESTS.clear()
    list(make_brain(server).stream_reply("hi"))
    body = REQUESTS[-1]
    assert body["think"] is False
    assert body["keep_alive"] == "30m"
    assert body["stream"] is True


def test_system_prompt_is_cache_stable(server):
    """The time must NOT be in the system prompt, or Ollama re-reads everything every minute."""
    REQUESTS.clear()
    brain = make_brain(server)
    list(brain.stream_reply("first"))
    list(brain.stream_reply("second"))
    sys1, sys2 = REQUESTS[0]["messages"][0], REQUESTS[1]["messages"][0]
    assert sys1 == sys2
    assert "[current time:" not in sys1["content"]
    assert "[current time:" in REQUESTS[1]["messages"][-1]["content"]
    # History keeps the clean message, without the time tag.
    assert REQUESTS[1]["messages"][1] == {"role": "user", "content": "first"}


def test_retries_without_think_on_old_servers(server):
    REQUESTS.clear()
    REJECT_THINK["on"] = True
    try:
        brain = make_brain(server)
        assert "".join(brain.stream_reply("hi")) == "Four."
        assert "think" not in REQUESTS[-1]
    finally:
        REJECT_THINK["on"] = False


def test_stats(server):
    brain = make_brain(server)
    list(brain.stream_reply("hi"))
    line = format_stats(brain.last_stats)
    assert "read 400 tok in 0.08s" in line
    assert "wrote 20 tok @ 67/s" in line


def test_localhost_becomes_ipv4():
    """On Windows, localhost tries IPv6 first and adds ~2s per request."""
    brain = Brain({"base_url": "http://localhost:11434/v1"}, {"name": "Stella"})
    assert brain.base_url == "http://127.0.0.1:11434/v1"
    assert brain.provider == "ollama"


def test_about_me_loaded_and_braces_safe(server, tmp_path):
    prompt = tmp_path / "p.md"
    prompt.write_text("You are {name}. Talk to {user_name}. A brace like {this} must not crash. {today}")
    about = tmp_path / "about.md"
    about.write_text("- Studies mechanical engineering")
    brain = Brain({"base_url": server + "/v1", "provider": "ollama"},
                  {"name": "Stella", "user_name": "Sam",
                   "system_prompt_file": str(prompt), "about_file": str(about)})
    sp = brain._system_prompt()
    assert sp.startswith("You are Stella. Talk to Sam. A brace like {this} must not crash.")
    assert "What you know about Sam" in sp
    assert "- Studies mechanical engineering" in sp


def test_missing_about_file_is_fine(server, tmp_path):
    brain = Brain({"base_url": server + "/v1", "provider": "ollama"},
                  {"name": "Stella", "user_name": "Sam", "about_file": str(tmp_path / "nope.md")})
    assert "What you know about" not in brain._system_prompt()


def test_complete_is_a_side_job(server):
    """Writing up a note: no tools, no history, no personality prompt, and <think> still stripped."""
    from stella.tools import ToolBox
    REQUESTS.clear()
    brain = Brain({"base_url": server + "/v1", "provider": "ollama"}, {"name": "Stella", "user_name": "Sam"},
                  tools=ToolBox({}))
    assert brain.tools is not None
    assert brain.complete("You write notes.", "the chat log", max_tokens=700) == "Four."
    body = REQUESTS[-1]
    assert "tools" not in body
    assert body["options"]["num_predict"] == 700
    assert body["messages"][0]["content"].startswith("You write notes.")
    assert body["messages"][1] == {"role": "user", "content": "the chat log"}
    assert brain.history == []
    list(brain.stream_reply("hi"))
    assert "tools" in REQUESTS[-1]           # normal replies still get her tools
