"""The model picker engine (stella/models.py) and Brain.set_model, against fake local servers.
No real network or GPU."""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella import models  # noqa: E402
from stella.brain import Brain  # noqa: E402
from stella.config import read_local  # noqa: E402

GB = 1024 ** 3
STATE: dict = {"requests": [], "tags": None, "show": {}, "models_status": 200, "openai_models": None,
               "slow": 0.0}

DEFAULT_TAGS = [
    {"name": "qwen3:8b", "size": int(5.2 * GB), "modified_at": "2026-12-01T10:00:00Z",
     "details": {"family": "qwen3", "parameter_size": "8.2B", "quantization_level": "Q4_K_M"}},
    {"name": "qwen3:14b", "size": int(9.3 * GB), "modified_at": "2026-12-02T10:00:00Z",
     "details": {"family": "qwen3", "parameter_size": "14.8B", "quantization_level": "Q4_K_M"}},
    {"name": "gemma3:12b", "size": int(8.1 * GB), "modified_at": "2026-12-03T10:00:00Z",
     "details": {"family": "gemma3", "parameter_size": "12.2B", "quantization_level": "Q4_K_M"}},
    {"name": "nomic-embed-text:latest", "size": 274 * 1024 * 1024, "modified_at": "2026-12-04T10:00:00Z",
     "details": {"family": "nomic-bert", "parameter_size": "137M", "quantization_level": "F16"}},
]
DEFAULT_SHOW = {
    "qwen3:8b": {"capabilities": ["completion", "tools", "thinking"]},
    "qwen3:14b": {"capabilities": ["completion", "tools", "thinking"]},
    "gemma3:12b": {"capabilities": ["completion", "vision"]},
    "nomic-embed-text:latest": {"capabilities": ["embedding"]},
}


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, obj, status=200):
        raw = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        STATE["requests"].append({"path": self.path, "auth": self.headers.get("Authorization")})
        if STATE["slow"]:
            time.sleep(STATE["slow"])
        if self.path == "/api/tags":
            if STATE["tags"] == "garbage":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"<html>nope</html>")
                return
            return self._json({"models": STATE["tags"] if STATE["tags"] is not None else DEFAULT_TAGS},
                              STATE["models_status"])
        if self.path == "/v1/models":
            data = STATE["openai_models"] if STATE["openai_models"] is not None else [
                {"id": "koboldcpp/Stheno-8B", "object": "model"}, {"id": "llava-v1.6", "object": "model"},
                {"id": "text-embedding-nomic", "object": "model"}]
            return self._json({"object": "list", "data": data}, STATE["models_status"])
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        STATE["requests"].append({"path": self.path, "body": body})
        if self.path == "/api/show":
            show = {**DEFAULT_SHOW, **STATE["show"]}.get(body.get("model"))
            if show is None:
                return self._json({"error": "model not found"}, 404)
            return self._json(show)
        if self.path == "/api/generate":
            return self._json({"done": True})
        if self.path == "/api/chat":
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for obj in ({"message": {"content": "ok"}, "done": False}, {"message": {"content": ""}, "done": True}):
                self.wfile.write((json.dumps(obj) + "\n").encode())
            return
        self._json({"error": "not found"}, 404)


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


@pytest.fixture(autouse=True)
def reset():
    STATE.update(requests=[], tags=None, show={}, models_status=200, openai_models=None, slow=0.0)
    yield


def cfg(url, provider="ollama", **extra):
    return {"base_url": url + "/v1", "provider": provider, "api_key": "k", **extra}


VRAM_12 = {"total_mb": 12282, "used_mb": 600, "free_mb": 11682, "ollama_mb": 0}


# ---------------------------------------------------------------------- addresses

def test_ollama_root_matches_brain():
    assert models.ollama_root("http://localhost:11434/v1/") == "http://127.0.0.1:11434"
    assert models.ollama_root("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    b = Brain({"base_url": "http://localhost:11434/v1", "model": "qwen3:8b"}, {"name": "Stella"})
    assert models.ollama_root("http://localhost:11434/v1") == b._ollama_root()
    assert models.provider_of({"base_url": "http://localhost:11434/v1"}) == "ollama"
    assert models.provider_of({"base_url": "http://127.0.0.1:5001/v1"}) == "openai"
    assert models.provider_of({"base_url": "http://127.0.0.1:5001/v1", "provider": "ollama"}) == "ollama"


# ---------------------------------------------------------------------- listing

def test_lists_ollama_models_with_details_and_capabilities(server):
    out = models.list_models(cfg(server), "qwen3:8b", vram=VRAM_12)
    assert out["ok"] and out["reason"] == "" and out["provider"] == "ollama" and out["current"] == "qwen3:8b"
    names = [m["name"] for m in out["models"]]
    assert "nomic-embed-text:latest" not in names                 # embedding-only: not a chat model
    assert [m["name"] for m in out["other"]] == ["nomic-embed-text:latest"]
    q8 = next(m for m in out["models"] if m["name"] == "qwen3:8b")
    assert q8["family"] == "qwen3" and q8["parameter_size"] == "8.2B" and q8["quantization"] == "Q4_K_M"
    assert q8["modified"] == "2026-12-01T10:00:00Z" and q8["size_gb"] == 5.2
    assert q8["capabilities"] == {"tools": True, "vision": False, "thinking": True, "embedding": False}
    assert q8["capabilities_from"] == "server"
    gemma = next(m for m in out["models"] if m["name"] == "gemma3:12b")
    assert gemma["capabilities"]["vision"] is True
    assert out["vision_model"] == "gemma3:12b"
    # asked /api/show for each model, by name
    shown = sorted(r["body"]["model"] for r in STATE["requests"] if r["path"] == "/api/show")
    assert shown == sorted(m["name"] for m in DEFAULT_TAGS)


def test_fit_verdicts_on_a_12gb_laptop(server):
    out = models.list_models(cfg(server), vram=VRAM_12)
    fit = {m["name"]: m["fit"] for m in out["models"]}
    assert fit["qwen3:8b"] == "fits"
    assert fit["qwen3:14b"] == "too_big"           # matches gpucheck: 14b wants a 16 GB card
    assert fit["gemma3:12b"] in ("fits", "tight")
    assert out["models"][0]["name"] == "qwen3:8b"  # what fits comes first
    assert out["models"][-1]["name"] == "qwen3:14b"
    assert out["vram"] == VRAM_12


def test_fit_is_tight_when_other_programs_hold_memory():
    size = int(5.2 * GB)
    busy = {"total_mb": 12282, "used_mb": 6000, "free_mb": 6282, "ollama_mb": 0}
    assert models.fit_verdict(size, VRAM_12)[0] == "fits"
    verdict, note = models.fit_verdict(size, busy)
    assert verdict == "tight" and "other programs" in note
    assert models.fit_verdict(size, None)[0] == "unknown"
    assert models.fit_verdict(0, VRAM_12)[0] == "unknown"


def test_vram_info_counts_her_own_loaded_brain_as_free():
    v = models.vram_info(mem=(9000, 12282), ollama_mb=6000)
    assert v == {"total_mb": 12282, "used_mb": 9000, "free_mb": 9282, "ollama_mb": 6000}
    assert models.vram_info(mem=(), ollama_mb=0) is None   # () = nvidia-smi gave nothing


def test_vram_info_none_without_nvidia(monkeypatch):
    from stella import gpucheck
    monkeypatch.setattr(gpucheck, "gpu_memory_mb", lambda: None)
    assert models.vram_info("http://127.0.0.1:1") is None


def test_old_ollama_without_capabilities_falls_back_to_name_hints(server):
    STATE["show"] = {name: {"details": {}} for name in DEFAULT_SHOW}
    out = models.list_models(cfg(server), vram=None)
    caps = {m["name"]: m["capabilities"] for m in out["models"] + out["other"]}
    assert caps["gemma3:12b"]["vision"] is True
    assert caps["qwen3:8b"]["tools"] is True and caps["qwen3:8b"]["thinking"] is True
    assert caps["nomic-embed-text:latest"]["embedding"] is True
    assert all(m["capabilities_from"] == "guess" for m in out["models"])
    assert all(m["fit"] == "unknown" for m in out["models"])


@pytest.mark.parametrize("name,vision", [
    ("llava:13b", True), ("qwen2.5vl:7b", True), ("gemma3:4b", True), ("gemma3:1b", False),
    ("llama3.2-vision:11b", True), ("minicpm-v:8b", True), ("qwen3:8b", False), ("mistral:7b", False)])
def test_vision_name_hints(name, vision):
    assert models.guess_capabilities(name)["vision"] is vision


def test_embedding_name_hints():
    for name in ("nomic-embed-text", "mxbai-embed-large", "bge-m3:latest", "all-minilm:22m"):
        assert models.guess_capabilities(name)["embedding"] is True, name
    assert models.guess_capabilities("qwen3:8b")["embedding"] is False


def test_openai_provider_lists_v1_models_with_the_key(server):
    out = models.list_models(cfg(server, provider="openai"), "koboldcpp/Stheno-8B", vram=VRAM_12)
    assert out["ok"] and out["provider"] == "openai"
    assert [m["name"] for m in out["models"]] == ["koboldcpp/Stheno-8B", "llava-v1.6"]
    assert [m["name"] for m in out["other"]] == ["text-embedding-nomic"]
    assert all(m["fit"] == "unknown" and m["source"] == "openai" for m in out["models"])
    assert out["vision_model"] == "llava-v1.6"
    req = next(r for r in STATE["requests"] if r["path"] == "/v1/models")
    assert req["auth"] == "Bearer k"
    assert not any(r["path"].startswith("/api/") for r in STATE["requests"])


def test_server_down_gives_empty_list_and_a_reason():
    out = models.list_models({"base_url": "http://127.0.0.1:9/v1", "provider": "ollama"}, vram=None)
    assert out["ok"] is False and out["models"] == [] and "reach" in out["reason"]
    out = models.list_models({"base_url": "http://127.0.0.1:9/v1", "provider": "openai"}, vram=None)
    assert out["ok"] is False and out["models"] == []


def test_garbage_and_errors_give_a_reason_not_an_exception(server):
    STATE["tags"] = "garbage"
    out = models.list_models(cfg(server), vram=None)
    assert out["ok"] is False and "model list" in out["reason"]
    STATE["tags"], STATE["models_status"] = None, 500
    out = models.list_models(cfg(server), vram=None)
    assert out["ok"] is False and "500" in out["reason"]


def test_slow_server_times_out_quickly(server, monkeypatch):
    monkeypatch.setattr(models, "LIST_TIMEOUT", 0.3)
    STATE["slow"] = 1.0
    t0 = time.perf_counter()
    out = models.list_models(cfg(server), vram=None)
    assert time.perf_counter() - t0 < 0.95
    assert out["ok"] is False and "too long" in out["reason"]


def test_no_chat_models_says_what_to_do(server):
    STATE["tags"] = [DEFAULT_TAGS[3]]
    out = models.list_models(cfg(server), vram=None)
    assert out["ok"] is False and "ollama pull" in out["reason"] and out["other"]


def test_model_capabilities_for_one_model(server):
    assert models.model_capabilities(cfg(server), "gemma3:12b")["vision"] is True
    assert models.model_capabilities(cfg(server), "qwen3:8b")["vision"] is False
    assert models.model_capabilities(cfg(server), "unknown-llava:7b")["vision"] is True   # 404: name hint
    assert models.model_capabilities(cfg(server, provider="openai"), "llava")["vision"] is True


def test_suggestions_have_pull_commands_and_12gb_fit():
    rows = {s["name"]: s for s in models.suggestions(installed=["qwen3:8b"])}
    for name in ("qwen3:8b", "qwen3:14b", "gemma3:12b", "llama3.2-vision:11b", "qwen3:4b"):
        assert rows[name]["command"] == f"ollama pull {name}"
    assert rows["qwen3:8b"]["fits_12gb"] and rows["qwen3:8b"]["installed"]
    assert rows["qwen3:14b"]["fits_12gb"] is False and rows["qwen3:14b"]["installed"] is False
    assert rows["gemma3:12b"]["fits_12gb"] and rows["gemma3:12b"]["vision"]
    assert rows["llama3.2-vision:11b"]["fits_12gb"] and rows["llama3.2-vision:11b"]["vision"]
    assert all(r["fit_here"] == "unknown" for r in rows.values())
    small = [r for r in rows.values() if r["size_gb"] < 4]
    assert len(small) >= 2


def test_find_installed_matches_latest_tag():
    assert models.find_installed("nomic-embed-text", ["nomic-embed-text:latest"]) == "nomic-embed-text:latest"
    assert models.find_installed("QWEN3:8b", ["qwen3:8b"]) == "qwen3:8b"
    assert models.find_installed("qwen3:4b", ["qwen3:8b"]) is None


# ---------------------------------------------------------------------- saved pick and precedence

def test_save_pick_keeps_other_settings(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"theme": "space"}))
    models.save_pick(tmp_path, "gemma3:12b")
    data = json.loads((tmp_path / "settings.json").read_text())
    assert data == {"theme": "space", "llm_model": "gemma3:12b"}
    assert models.saved_pick(tmp_path) == "gemma3:12b"
    models.save_pick(tmp_path, None)
    assert json.loads((tmp_path / "settings.json").read_text()) == {"theme": "space"}
    assert not list(tmp_path.glob(".settings-*"))    # no temp files left behind


def test_broken_settings_file_is_ignored(tmp_path):
    (tmp_path / "settings.json").write_text("{not json")
    assert models.saved_pick(tmp_path) == ""
    models.save_pick(tmp_path, "qwen3:8b")
    assert models.saved_pick(tmp_path) == "qwen3:8b"


def test_precedence_local_then_pick_then_config(tmp_path):
    base = {"llm": {"model": "auto"}}
    have = lambda: ["qwen3:8b", "gemma3:12b"]          # noqa: E731
    # nothing saved, nothing local: config.yaml (auto stays auto for Brain/main to resolve)
    assert models.startup_model(base, tmp_path, {}, installed=have) == ("auto", "config.yaml")
    # his pick on the page beats config.yaml
    models.save_pick(tmp_path, "gemma3:12b")
    assert models.startup_model(base, tmp_path, {}, installed=have) == ("gemma3:12b", "your pick on her page")
    # an explicit llm.model in config.local.yaml beats his pick
    local = {"llm": {"model": "qwen3:8b"}}
    assert models.startup_model(base, tmp_path, local, installed=have) == ("qwen3:8b", "config.local.yaml")
    # config.local.yaml without llm.model doesn't count
    assert models.startup_model(base, tmp_path, {"llm": {"temperature": 0.5}}, installed=have)[0] == "gemma3:12b"


def test_saved_pick_no_longer_installed_falls_back(tmp_path):
    models.save_pick(tmp_path, "llava:13b")
    model, src = models.startup_model({"llm": {"model": "qwen3:8b"}}, tmp_path, {}, installed=lambda: ["qwen3:8b"])
    assert model == "qwen3:8b" and "isn't installed" in src
    # server not answering: trust the pick
    model, src = models.startup_model({"llm": {"model": "qwen3:8b"}}, tmp_path, {}, installed=lambda: None)
    assert model == "llava:13b"


def test_read_local_only_reads_the_local_file(tmp_path):
    (tmp_path / "config.yaml").write_text("llm:\n  model: auto\n")
    assert read_local(tmp_path / "config.yaml") == {}
    (tmp_path / "config.local.yaml").write_text("llm:\n  model: qwen3:14b\n")
    before = (tmp_path / "config.local.yaml").read_text()
    assert read_local(tmp_path / "config.yaml") == {"llm": {"model": "qwen3:14b"}}
    assert (tmp_path / "config.local.yaml").read_text() == before
    (tmp_path / "config.local.yaml").write_text("llm: [broken\n")
    assert read_local(tmp_path / "config.yaml") == {}


# ---------------------------------------------------------------------- switching the brain

def make_brain(url, provider="ollama"):
    return Brain({"base_url": url + "/v1", "provider": provider, "model": "qwen3:8b", "api_key": "k"},
                 {"name": "Stella", "user_name": "Sam"})


def wait_for(cond, seconds=3.0):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_set_model_switches_resets_caches_and_warms(server):
    b = make_brain(server)
    b._send_think, b._openai_tools_ok = False, False
    out = b.set_model("gemma3:12b")
    assert out == {"ok": True, "model": "gemma3:12b", "previous": "qwen3:8b", "reason": "", "warming": True}
    assert b.model == "gemma3:12b" and b._send_think is True and b._openai_tools_ok is True
    assert wait_for(lambda: b.warm_state == "ready")
    unload = [r for r in STATE["requests"] if r["path"] == "/api/generate"]
    assert unload and unload[0]["body"] == {"model": "qwen3:8b", "keep_alive": 0}   # let go, never delete
    chat = [r for r in STATE["requests"] if r["path"] == "/api/chat"]
    assert chat and chat[-1]["body"]["model"] == "gemma3:12b"
    assert not any(r["path"] in ("/api/pull", "/api/delete") for r in STATE["requests"])


def test_set_model_refuses_what_isnt_installed(server):
    b = make_brain(server)
    out = b.set_model("llava:34b")
    assert out["ok"] is False and "ollama pull llava:34b" in out["reason"] and b.model == "qwen3:8b"
    assert b.set_model("../../etc")["ok"] is False
    assert b.set_model("")["ok"] is False
    assert not any(r["path"] == "/api/chat" for r in STATE["requests"])


def test_set_model_when_server_is_down_keeps_the_old_one():
    b = Brain({"base_url": "http://127.0.0.1:9/v1", "provider": "ollama", "model": "qwen3:8b"}, {"name": "Stella"})
    out = b.set_model("gemma3:12b")
    assert out["ok"] is False and "can't check" in out["reason"] and b.model == "qwen3:8b"


def test_set_model_same_model_or_no_warm(server):
    b = make_brain(server)
    assert b.set_model("qwen3:8b", installed=["qwen3:8b"]) == {
        "ok": True, "model": "qwen3:8b", "previous": "qwen3:8b", "reason": "", "warming": False}
    out = b.set_model("nomic-embed-text", installed=["nomic-embed-text:latest"], warm=False)
    assert out["ok"] and out["model"] == "nomic-embed-text:latest" and out["warming"] is False
    assert STATE["requests"] == []          # installed list given, no warmup: no requests at all


def test_set_model_openai_provider_checks_v1_models(server):
    b = make_brain(server, provider="openai")
    out = b.set_model("llava-v1.6", warm=False)
    assert out["ok"] and b.model == "llava-v1.6"
    assert any(r["path"] == "/v1/models" for r in STATE["requests"])


def test_switch_model_saves_the_pick(server, tmp_path):
    b = make_brain(server)
    out = models.switch_model(b, "gemma3:12b", tmp_path, warm=False)
    assert out["ok"] and out["saved"] and models.saved_pick(tmp_path) == "gemma3:12b"
    out = models.switch_model(b, "nope:1b", tmp_path, warm=False)
    assert out["ok"] is False and out["saved"] is False and models.saved_pick(tmp_path) == "gemma3:12b"


def test_failed_warmup_is_reported_not_raised():
    b = Brain({"base_url": "http://127.0.0.1:9/v1", "provider": "ollama", "model": "qwen3:8b"}, {"name": "Stella"})
    out = b.set_model("gemma3:12b", installed=["qwen3:8b", "gemma3:12b"])
    assert out["ok"] and out["warming"] and b.model == "gemma3:12b"
    assert wait_for(lambda: b.warm_state.startswith("failed:"), 15)
    assert "couldn't reach the LLM" in b.warm_state
