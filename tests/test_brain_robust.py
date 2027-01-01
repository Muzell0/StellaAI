"""Brain edge cases: a model that won't stop calling tools, servers that answer in the wrong format,
OpenAI-style servers (KoboldCpp, LM Studio) with and without tool support, and readable errors."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.brain import MAX_TOOL_ROUNDS, Brain, BrainFormatError, explain_error  # noqa: E402
from stella.tools import ToolBox  # noqa: E402

STATE = {"mode": "normal", "requests": []}


def _ndjson(handler, objs, status=200):
    handler.send_response(status)
    handler.send_header("Content-Type", "application/x-ndjson")
    handler.end_headers()
    for o in objs:
        handler.wfile.write((json.dumps(o) + "\n").encode())


def _sse(handler, objs):
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.end_headers()
    for o in objs:
        handler.wfile.write(("data: " + json.dumps(o) + "\n\n").encode())
    handler.wfile.write(b"data: [DONE]\n\n")


def _chunk(delta, finish=None):
    return {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        STATE["requests"].append(body)
        mode, last = STATE["mode"], body["messages"][-1]
        if self.path.startswith("/api/chat"):
            if mode == "garbage":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"<html>not ollama</html>\n")
                return
            if mode == "loop" and body.get("tools"):
                _ndjson(self, [{"message": {"content": "", "tool_calls": [
                    {"function": {"name": "get_time", "arguments": {"n": len(STATE["requests"])}}}]}, "done": True}])
                return
            if mode == "same" and body.get("tools"):
                _ndjson(self, [{"message": {"content": "", "tool_calls": [
                    {"function": {"name": "get_time", "arguments": {}}}]}, "done": True}])
                return
            _ndjson(self, [{"message": {"content": "It's late."}, "done": False},
                           {"message": {"content": ""}, "done": True}])
            return
        # OpenAI-style /v1/chat/completions
        if mode == "openai_refuse" and body.get("tools"):
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": "tools not supported"}}).encode())
            return
        if body.get("tools") and last["role"] == "user" and "time" in str(last["content"]):
            _sse(self, [
                _chunk({"role": "assistant", "tool_calls": [{"index": 0, "id": "call_9", "type": "function",
                                                              "function": {"name": "get_time", "arguments": ""}}]}),
                _chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}),
                _chunk({}, "tool_calls")])
            return
        text = "Tool says " + last["content"][:12] if last["role"] == "tool" else "Plain answer"
        _sse(self, [_chunk({"role": "assistant", "content": text}), _chunk({}, "stop")])


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


@pytest.fixture(autouse=True)
def reset():
    STATE["mode"], STATE["requests"] = "normal", []
    yield


def brain(url, provider="ollama"):
    return Brain({"base_url": url + "/v1", "provider": provider, "model": "qwen3:8b"},
                 {"name": "Stella", "user_name": "Sam"}, tools=ToolBox({"groups": ["timers"]}))


def test_endless_tool_calls_still_end_in_an_answer(server):
    STATE["mode"] = "loop"
    b = brain(server)
    assert "".join(b.stream_reply("what time is it")).strip() == "It's late."
    final = STATE["requests"][-1]
    assert "tools" not in final                                   # last round: no tools, must answer
    assert any(m["role"] == "system" and "answer him now" in m["content"] for m in final["messages"])
    assert len(STATE["requests"]) == MAX_TOOL_ROUNDS + 1


def test_repeating_the_same_call_skips_to_the_answer(server):
    STATE["mode"] = "same"
    b = brain(server)
    assert "".join(b.stream_reply("what time is it")).strip() == "It's late."
    assert len(STATE["requests"]) == 3        # call, same call again (not run twice), then the answer
    assert [n for n, _, _ in b.last_tool_calls] == ["get_time"]


def test_wrong_format_is_a_clear_error(server):
    STATE["mode"] = "garbage"
    with pytest.raises(BrainFormatError) as e:
        list(brain(server).stream_reply("hi"))
    line, hint = explain_error(e.value)
    assert "llm.provider" in line + hint


def test_openai_server_runs_tools(server):
    b = brain(server, "openai")
    out = "".join(b.stream_reply("what time is it"))
    assert out.startswith("Tool says Time:")
    assert [n for n, _, _ in b.last_tool_calls] == ["get_time"]
    follow = STATE["requests"][-1]["messages"]
    tool_msg = follow[-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "call_9"
    assert follow[-2]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_openai_server_without_tool_support_still_answers(server, capsys):
    STATE["mode"] = "openai_refuse"
    b = brain(server, "openai")
    assert "".join(b.stream_reply("hello")) == "Plain answer"
    assert "refused tools" in capsys.readouterr().out
    assert "tools" not in STATE["requests"][-1]
    # From then on tools stay off and the time rides along on his message instead.
    list(b.stream_reply("and now"))
    assert "tools" not in STATE["requests"][-1]
    assert "[current time:" in STATE["requests"][-1]["messages"][-1]["content"]


@pytest.mark.parametrize("err, expect", [
    (ConnectionRefusedError("[Errno 111] Connection refused"), "Is Ollama"),
    (RuntimeError('Ollama error 404: {"error": "model \\"qwen3:8b\\" not found"}'), "ollama pull qwen3:8b"),
    (TimeoutError("timed out"), "smaller llm.model"),
    (ValueError("something odd"), "llm.provider"),
])
def test_explain_error(err, expect):
    line, hint = explain_error(err, "qwen3:8b")
    assert expect in line + " " + hint
