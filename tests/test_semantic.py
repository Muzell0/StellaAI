"""Meaning search over notes: embeddings from a fake local Ollama, on top of BM25. No real network."""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella import semantic as sem  # noqa: E402
from stella.knowledge import FolderWatcher, KnowledgeBase  # noqa: E402
from stella.semantic import (EmbeddingCache, OllamaEmbedder, SemanticIndex, build_semantic,  # noqa: E402
                             fuse, ollama_root, semantic_settings)
from stella.tools import ToolBox  # noqa: E402

# Deterministic "meaning": words that mean the same thing share a dimension, so a paraphrase with
# none of a note's words still lands next to it. Dimension 0 is a small constant for every text.
CONCEPTS = [
    {"car", "automobile", "vehicle", "tire", "tires", "oil", "miles"},
    {"ssd", "drive", "storage", "crucial", "samsung"},
    {"fan", "fans", "exhaust", "intake", "airflow", "cooling"},
    {"roblox", "prompting", "prompts", "boss", "bosses"},
    {"sleep", "tired", "bedtime", "rest", "nap"},
]


def fake_embedding(text: str) -> list[float]:
    vec = [0.05] + [0.0] * len(CONCEPTS)
    for word in "".join(ch.lower() if ch.isalnum() else " " for ch in text).split():
        for d, words in enumerate(CONCEPTS, 1):
            if word in words:
                vec[d] += 1.0
    return vec


class FakeOllama:
    """Just enough of Ollama: GET /api/tags and POST /api/embed, with switches for trouble."""

    def __init__(self, models=("nomic-embed-text:latest", "qwen3:8b")):
        self.models = list(models)
        self.mode = "ok"            # ok / error / badjson / wrongshape / slow
        self.embedded = []          # every text it was asked to embed
        self.requests = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body: bytes):
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/tags":
                    self._send(200, json.dumps({"models": [{"name": m} for m in outer.models]}).encode())
                else:
                    self._send(404, b'{"error":"not found"}')

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path != "/api/embed":
                    return self._send(404, b'{"error":"not found"}')
                outer.requests += 1
                if outer.mode == "error":
                    return self._send(500, b'{"error":"model crashed"}')
                if outer.mode == "badjson":
                    return self._send(200, b"this is not json {")
                if outer.mode == "slow":
                    time.sleep(1.5)
                texts = body.get("input") or []
                if isinstance(texts, str):
                    texts = [texts]
                outer.embedded.extend(texts)
                rows = [fake_embedding(t) for t in texts]
                if outer.mode == "wrongshape":
                    rows = rows[:-1]
                self._send(200, json.dumps({"model": body.get("model"), "embeddings": rows}).encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def docs_embedded(self):
        return [t for t in self.embedded if t.startswith("search_document: ")]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


NOTES = {
    "Home.md": "# Home\n\nThe center of the vault. See [[SSD picks]].\n",
    "Setup/SSD picks.md": "# SSD picks\n\nFor gaming, the Crucial P3 Plus 4TB is the budget pick. "
                          "The Samsung 990 Pro is faster but pricier.\n",
    "Setup/Fan orientation.md": "# Fan orientation\n\nTop fans should exhaust, front fans intake.\n",
    "Life/Car care.md": "# Car care\n\nRotate the tires every 5,000 miles and change the oil twice a year.\n",
}


@pytest.fixture
def ollama():
    server = FakeOllama()
    yield server
    server.close()


@pytest.fixture
def vault(tmp_path):
    for rel, text in NOTES.items():
        p = tmp_path / "Vault" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return tmp_path / "Vault"


def make_index(ollama, cache_dir, said=None, query_timeout=6.0):
    emb = OllamaEmbedder(ollama.url, "nomic-embed-text", query_timeout=query_timeout)
    return SemanticIndex(emb, cache_dir, min_score=0.5, say=(said.append if said is not None else (lambda m: None)))


def ready_kb(vault, ollama, cache_dir, said=None, **kw):
    idx = make_index(ollama, cache_dir, said, **kw)
    assert idx.check() == "ready"
    kb = KnowledgeBase([{"name": "Test", "path": str(vault)}], semantic=idx)
    kb.refresh()
    assert idx.wait_idle(10) and idx.ready
    return kb, idx


QUESTION = "how do I look after my automobile"   # not one word in common with the car note


def test_paraphrase_found_by_meaning_not_keywords(vault, ollama, tmp_path):
    plain = KnowledgeBase([{"name": "Test", "path": str(vault)}])
    assert all(c.note.title != "Car care" for c, _ in plain.search(QUESTION))   # BM25 alone misses it

    kb, _ = ready_kb(vault, ollama, tmp_path / "emb")
    hits = kb.search(QUESTION)
    assert hits[0][0].note.title == "Car care"
    assert isinstance(hits[0][1], float)
    # Keyword questions still rank the same note first, and junk still finds nothing.
    assert kb.search("which ssd for gaming")[0][0].note.title == "SSD picks"
    assert kb.search("fans exhaust")[0][0].note.title == "Fan orientation"
    assert kb.search("quantum chromodynamics") == []
    # The notes tool sees it too, in the same shape as before.
    out = ToolBox({}, knowledge=kb).run("search_notes", {"query": QUESTION})
    assert out.startswith('[1] Note "Life/Car care"') and "Rotate the tires" in out


def test_documents_and_queries_use_nomic_prefixes(vault, ollama, tmp_path):
    kb, _ = ready_kb(vault, ollama, tmp_path / "emb")
    kb.search(QUESTION)
    assert len(ollama.docs_embedded()) == 4
    assert "search_query: " + QUESTION in ollama.embedded


def test_cache_means_unchanged_notes_are_never_embedded_again(vault, ollama, tmp_path):
    cache = tmp_path / "emb"
    ready_kb(vault, ollama, cache)
    assert len(ollama.docs_embedded()) == 4
    assert (cache / "nomic-embed-text.npy").exists() and (cache / "nomic-embed-text.json").exists()

    said = []
    kb2, idx2 = ready_kb(vault, ollama, cache, said)         # a restart: same notes, same model
    assert len(ollama.docs_embedded()) == 4                  # no new embed calls for documents
    assert any("4 sections (4 from cache)" in m for m in said)
    assert kb2.search(QUESTION)[0][0].note.title == "Car care"

    # Edit one note: only its section is embedded again, live, without a restart.
    note = vault / "Life" / "Car care.md"
    note.write_text("# Car care\n\nRotate the tires every 6,000 miles now.\n", encoding="utf-8")
    os.utime(note, (time.time() + 5, time.time() + 5))
    kb2.refresh()
    assert idx2.wait_idle(10)
    assert len(ollama.docs_embedded()) == 5
    assert "6,000" in kb2.search(QUESTION)[0][0].text
    # The saved cache keeps only what's still in use.
    meta = json.loads((cache / "nomic-embed-text.json").read_text(encoding="utf-8"))
    assert len(meta["keys"]) == 4 and meta["model"] == "nomic-embed-text"


def test_cache_for_another_model_is_ignored(tmp_path):
    c = EmbeddingCache(tmp_path, "nomic-embed-text")
    c.add(["a", "b"], np.eye(2, dtype=np.float32))
    c.save()
    assert len(EmbeddingCache(tmp_path, "nomic-embed-text").vectors) == 2
    (tmp_path / "nomic-embed-text.json").write_text(json.dumps({"model": "other", "keys": ["a", "b"]}))
    assert EmbeddingCache(tmp_path, "nomic-embed-text").vectors == {}


def test_watch_folder_drop_is_found_by_meaning(vault, ollama, tmp_path):
    drop = tmp_path / "Drop"
    drop.mkdir()
    idx = make_index(ollama, tmp_path / "emb")
    assert idx.check() == "ready"
    kb = KnowledgeBase([{"name": "Test", "path": str(vault)}], watch={"path": str(drop)}, semantic=idx)
    watcher = FolderWatcher(kb, seconds=1)
    watcher.poll()
    assert idx.wait_idle(10)
    (drop / "Evening.txt").write_text("Bedtime routine: lights out by eleven, no screens.\n", encoding="utf-8")
    watcher.poll()
    assert watcher.poll() == ["Evening.txt"]
    assert idx.wait_idle(10)
    assert kb.search("I'm always so tired lately")[0][0].note.title == "Evening"


def test_auto_mode_with_model_missing_stays_keyword_only(vault, ollama, tmp_path):
    ollama.models = ["qwen3:8b"]
    cfg = {"semantic": "auto", "embed_model": "nomic-embed-text"}
    idx, line = build_semantic(cfg, {"base_url": ollama.url + "/v1", "provider": "ollama"}, tmp_path / "emb")
    assert idx is None
    assert "ollama pull nomic-embed-text" in line and "keyword search" in line
    kb = KnowledgeBase([{"name": "Test", "path": str(vault)}], semantic=idx)
    assert kb.search("which ssd for gaming")[0][0].note.title == "SSD picks"
    assert ollama.requests == 0                               # nothing embedded, nothing pulled


def test_on_mode_says_clearly_when_the_model_is_missing(ollama, tmp_path):
    ollama.models = []
    idx, line = build_semantic({"semantic": "on"}, {"base_url": ollama.url, "provider": "ollama"}, tmp_path)
    assert idx is None
    assert "knowledge.semantic is on" in line and "ollama pull nomic-embed-text" in line


def test_build_semantic_modes(ollama, tmp_path):
    llm = {"base_url": ollama.url + "/v1", "provider": "ollama"}
    idx, line = build_semantic({}, llm, tmp_path)                           # auto by default
    assert idx is not None and idx.enabled and "meaning search on" in line
    assert build_semantic({"semantic": "off"}, llm, tmp_path) == (None, "")
    assert build_semantic({"semantic": False}, llm, tmp_path) == (None, "")  # YAML's bare off
    # auto with a brain that isn't Ollama (KoboldCpp, LM Studio): keyword search, no boot noise
    assert build_semantic({}, {"base_url": "http://127.0.0.1:5001/v1"}, tmp_path) == (None, "")


def test_ollama_not_answering_at_boot(tmp_path):
    llm = {"base_url": "http://127.0.0.1:9/v1", "provider": "ollama"}   # nothing listens there
    idx, line = build_semantic({"semantic": "auto"}, llm, tmp_path)
    assert idx is not None and not idx.enabled and "isn't answering" in line
    assert idx.rank("anything", [object()]) is None


@pytest.mark.parametrize("trouble", ["error", "badjson", "wrongshape", "slow"])
def test_ollama_trouble_falls_back_to_keywords(vault, ollama, tmp_path, trouble):
    said = []
    kb, idx = ready_kb(vault, ollama, tmp_path / "emb", said, query_timeout=0.5)
    ollama.mode = trouble
    hits = kb.search("which ssd for gaming")                  # never raises
    assert hits[0][0].note.title == "SSD picks"
    assert kb.search("fans exhaust")[0][0].note.title == "Fan orientation"
    warnings = [m for m in said if "meaning search paused" in m]
    assert len(warnings) == 1 and "Keyword search still works" in warnings[0]   # logged once
    # Ollama recovers: after the short pause, meaning search comes back by itself.
    ollama.mode = "ok"
    idx._query_paused_until = 0.0
    assert kb.search(QUESTION)[0][0].note.title == "Car care"
    assert any("meaning search is back" in m for m in said)


def test_index_build_failure_is_harmless_and_retried(vault, ollama, tmp_path, monkeypatch):
    said = []
    ollama.mode = "error"
    idx = make_index(ollama, tmp_path / "emb", said)
    assert idx.check() == "ready"
    kb = KnowledgeBase([{"name": "Test", "path": str(vault)}], semantic=idx)
    kb.refresh()
    assert idx.wait_idle(10) and not idx.ready
    assert kb.search("which ssd for gaming")[0][0].note.title == "SSD picks"   # keywords meanwhile
    assert sum("meaning search paused" in m for m in said) == 1
    ollama.mode = "ok"
    monkeypatch.setattr(sem, "RETRY_SECONDS", -1.0)           # right away, even when the clock has not ticked yet (Windows)
    kb.search(QUESTION)                                       # kicks off the retry in the background
    assert idx.wait_idle(10) and idx.ready
    assert kb.search(QUESTION)[0][0].note.title == "Car care"


def test_search_is_keyword_only_until_the_index_is_ready(vault, ollama, tmp_path):
    idx = make_index(ollama, tmp_path / "emb")
    idx.enabled = True
    kb = KnowledgeBase([{"name": "Test", "path": str(vault)}], semantic=idx)
    kb.refresh()
    idx.wait_idle(10)
    idx.ready = False                                         # as if still building
    assert all(c.note.title != "Car care" for c, _ in kb.search(QUESTION))


def test_helpers():
    assert ollama_root("http://localhost:11434/v1") == "http://127.0.0.1:11434"
    assert ollama_root("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    s = semantic_settings({}, {})
    assert s["mode"] == "auto" and s["model"] == "nomic-embed-text" and s["ollama"]
    assert semantic_settings({"semantic": True}, {})["mode"] == "on"
    assert semantic_settings({"semantic": "bogus"}, {})["mode"] == "auto"
    assert sem._has_model(["nomic-embed-text:latest"], "nomic-embed-text")
    assert not sem._has_model(["nomic-embed-text:v1.5"], "nomic-embed-text:latest")
    # A section both searches like beats one only one of them likes.
    assert [i for i, _ in fuse([(1, 9.0), (2, 5.0)], [(3, 0.9), (2, 0.8)])][0] == 2
