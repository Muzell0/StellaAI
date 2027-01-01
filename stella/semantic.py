"""Meaning search for your notes: local embeddings from Ollama, on top of keyword (BM25) search.

Keyword search finds a note when you use its words. This finds it when you use other words that
mean the same thing ("looking after my car" finds a note about rotating tires). It runs entirely on
your PC through Ollama's embedding API, and it's optional:

    knowledge:
      semantic: auto              # auto / on / off
      embed_model: nomic-embed-text

auto uses it only if Ollama already has the model (checked once at boot; nothing is ever pulled or
installed for you). To turn it on: ollama pull nomic-embed-text, then restart Stella.

How it works: every section of every note gets turned into a list of numbers (an embedding) once,
and those are cached in embeddings/ in her data folder, keyed by the section's text and the model, so a restart or
an edit only embeds what's new or changed. The index builds in a background thread, so boot is never
slower; until it's ready, search is keyword only. At search time the question gets embedded too, and
the sections closest in meaning are merged with the keyword hits (reciprocal rank fusion). If Ollama
is down, slow, or answers with junk, that search quietly falls back to keywords and the console says
so once. Nothing here ever writes to your notes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "nomic-embed-text"
MODES = ("auto", "on", "off")
BATCH = 32                  # sections per /api/embed request
MAX_CHARS = 2000            # a section is ~900 chars; this only guards odd giant paragraphs
RRF_K = 60                  # reciprocal rank fusion constant (the usual value from the paper)
SEM_TOP = 20                # how many meaning matches take part in the fusion
RETRY_SECONDS = 60.0        # after a failed index build, wait this long before trying again
QUERY_PAUSE_SECONDS = 30.0  # after a failed question embed, keyword only for this long (keeps her snappy)
BOOT_RETRY_SECONDS = 20.0   # Ollama not up yet at boot (both starting with Windows): look again this often...
BOOT_RETRY_FOR = 180.0      # ...for this long


class EmbedError(Exception):
    """Ollama couldn't embed: down, timed out, missing model, or an answer that made no sense."""


def ollama_root(base_url: str) -> str:
    """Ollama's own address from llm.base_url, the same way the brain does it:
    http://localhost:11434/v1 -> http://127.0.0.1:11434 (localhost costs ~2s on Windows)."""
    url = str(base_url or "http://127.0.0.1:11434/v1").rstrip("/").replace("://localhost", "://127.0.0.1")
    return url[: -len("/v1")] if url.endswith("/v1") else url


def semantic_settings(knowledge_cfg: dict | None, llm_cfg: dict | None = None) -> dict:
    """knowledge.semantic (auto/on/off), knowledge.embed_model, and where Ollama is."""
    kc, lc = knowledge_cfg or {}, llm_cfg or {}
    mode = kc.get("semantic", "auto")
    if mode is True:                  # YAML turns a bare on/off into True/False
        mode = "on"
    elif mode is False or mode is None:
        mode = "off"
    mode = str(mode).strip().lower()
    if mode not in MODES:
        mode = "auto"
    base_url = lc.get("base_url", "http://127.0.0.1:11434/v1")
    provider = str(lc.get("provider", "auto") or "auto").lower()
    if provider == "auto":
        provider = "ollama" if ":11434" in str(base_url) else "openai"
    try:
        min_score = float(kc.get("semantic_min_score", 0.5))
    except (TypeError, ValueError):
        min_score = 0.5
    return {"mode": mode, "model": str(kc.get("embed_model") or DEFAULT_MODEL).strip(),
            "url": ollama_root(base_url), "ollama": provider == "ollama",
            "min_score": min_score, "keep_alive": lc.get("keep_alive", "30m")}


def _has_model(names: list[str], model: str) -> bool:
    """Ollama lists "nomic-embed-text:latest"; config usually says "nomic-embed-text"."""
    want = model.lower()
    for n in names:
        n = str(n or "").lower()
        if n == want or (":" not in want and n == want + ":latest"):
            return True
    return False


def _prefixes(model: str) -> tuple[str, str]:
    """Nomic's models are trained with task prefixes and work noticeably better with them."""
    if "nomic" in model.lower():
        return "search_document: ", "search_query: "
    return "", ""


# ---------------------------------------------------------------------- talking to Ollama

class OllamaEmbedder:
    def __init__(self, url: str, model: str = DEFAULT_MODEL, keep_alive="30m",
                 timeout: float = 120.0, query_timeout: float = 6.0) -> None:
        import httpx
        self.url = url.rstrip("/")
        self.model = model
        self.keep_alive = keep_alive
        self.timeout = httpx.Timeout(timeout, connect=3.0)
        self.query_timeout = httpx.Timeout(query_timeout, connect=2.0)
        self._http = httpx.Client()

    def models(self) -> list[str] | None:
        """What Ollama has downloaded, or None if it isn't answering. Only looks; never pulls."""
        try:
            r = self._http.get(self.url + "/api/tags", timeout=2.0)
            r.raise_for_status()
            return [str(m.get("name", "")) for m in r.json().get("models", []) if isinstance(m, dict)]
        except Exception:
            return None

    def embed(self, texts: list[str], quick: bool = False) -> np.ndarray:
        """One float32 row per text, each scaled to length 1 (so a dot product is cosine similarity)."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        body = {"model": self.model, "input": [t[:MAX_CHARS] for t in texts], "truncate": True}
        if self.keep_alive is not None:
            body["keep_alive"] = self.keep_alive
        try:
            r = self._http.post(self.url + "/api/embed", json=body,
                                timeout=self.query_timeout if quick else self.timeout)
        except Exception as e:
            raise EmbedError(f"Ollama didn't answer ({type(e).__name__})") from None
        if r.status_code != 200:
            detail = ""
            try:
                detail = str(r.json().get("error", ""))[:160]
            except Exception:
                pass
            raise EmbedError(f"Ollama said {r.status_code}" + (f": {detail}" if detail else ""))
        try:
            rows = r.json()["embeddings"]
            mat = np.asarray(rows, dtype=np.float32)
        except Exception:
            raise EmbedError("Ollama's answer wasn't embeddings") from None
        if mat.ndim != 2 or mat.shape[0] != len(texts) or mat.shape[1] == 0 or not np.isfinite(mat).all():
            raise EmbedError("Ollama's answer wasn't embeddings")
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms


# ---------------------------------------------------------------------- the on-disk cache

class EmbeddingCache:
    """Embeddings by section fingerprint, for one model, in <data folder>/embeddings/<model>.npy + .json.

    The fingerprint is a hash of exactly the text that was embedded (and the model is in the file
    name and checked on load), so an edited section gets a new fingerprint and is embedded again,
    while everything unchanged is reused across restarts."""

    def __init__(self, folder: Path | None, model: str) -> None:
        self.model = model
        self.vectors: dict[str, np.ndarray] = {}
        self.dim = 0
        self.folder = Path(folder) if folder else None
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._") or "model"
        self._npy = self.folder / f"{safe}.npy" if self.folder else None
        self._meta = self.folder / f"{safe}.json" if self.folder else None
        self.load()

    def load(self) -> None:
        if self._npy is None or not (self._npy.exists() and self._meta.exists()):
            return
        try:
            meta = json.loads(self._meta.read_text(encoding="utf-8"))
            mat = np.load(self._npy, allow_pickle=False)
            keys = meta.get("keys") or []
            if meta.get("model") != self.model or mat.ndim != 2 or mat.shape[0] != len(keys):
                return                                     # another model's numbers, or half-written: start over
            self.dim = int(mat.shape[1])
            self.vectors = {k: mat[i] for i, k in enumerate(keys)}
        except Exception:
            self.vectors, self.dim = {}, 0

    def save(self, keep: set[str] | None = None) -> None:
        """Write it out (only what's still in use when keep is given). Atomic: a crash mid-save
        leaves the old cache, never a broken one."""
        if self._npy is None:
            return
        if keep is not None:
            self.vectors = {k: v for k, v in self.vectors.items() if k in keep}
        keys = list(self.vectors)
        mat = np.stack([self.vectors[k] for k in keys]) if keys else np.zeros((0, self.dim), dtype=np.float32)
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            tmp_npy = self._npy.with_name(self._npy.stem + ".tmp.npy")
            tmp_meta = self._meta.with_suffix(".json.tmp")
            np.save(tmp_npy, mat.astype(np.float32), allow_pickle=False)
            tmp_meta.write_text(json.dumps({"model": self.model, "dim": self.dim, "keys": keys}), encoding="utf-8")
            os.replace(tmp_npy, self._npy)
            os.replace(tmp_meta, self._meta)
        except OSError as e:
            print(f"[notes] couldn't save the meaning-search cache: {e}")

    def add(self, keys: list[str], mat: np.ndarray) -> None:
        if mat.shape[0] and self.dim and mat.shape[1] != self.dim:   # the model changed under the same name
            self.vectors = {}
        if mat.shape[0]:
            self.dim = int(mat.shape[1])
        for k, row in zip(keys, mat):
            self.vectors[k] = row


# ---------------------------------------------------------------------- the index

class SemanticIndex:
    """Embeddings for a KnowledgeBase's sections, built in the background, searched with numpy."""

    def __init__(self, embedder: OllamaEmbedder, cache_dir: Path | None = None,
                 min_score: float = 0.5, say=print) -> None:
        self.embedder = embedder
        self.model = embedder.model
        self.cache = EmbeddingCache(cache_dir, self.model)
        self.min_score = float(min_score)
        self.say = say                          # where console lines go (main passes status)
        self.doc_prefix, self.query_prefix = _prefixes(self.model)
        self.enabled = False                    # set by check(): the model is there
        self.ready = False                      # the first full build is done
        self._lock = threading.Lock()
        self._jobs = threading.Lock()           # keeps "work waiting" and "idle" from crossing
        self._wake = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._want = None                       # the latest list of chunks to cover
        self._thread: threading.Thread | None = None
        self._failed_at = 0.0
        self._query_paused_until = 0.0
        self._warned = False
        self._queries: OrderedDict[str, np.ndarray] = OrderedDict()
        self._view = None                       # (chunks list, cache version) -> (row numbers, matrix)
        self._version = 0
        self.stats = {"sections": 0, "cached": 0, "embedded": 0}

    # ------------------------------------------------------------------ boot

    def check(self) -> str:
        """Once at boot: "ready" (Ollama has the model), "missing" (Ollama is up, model isn't),
        or "unreachable". Never pulls or installs anything."""
        names = self.embedder.models()
        if names is None:
            return "unreachable"
        if not _has_model(names, self.model):
            return "missing"
        self.enabled = True
        return "ready"

    def wait_for_ollama(self) -> None:
        """Ollama wasn't up at boot (it often starts with Windows at the same time as Stella): look
        again in the background for a few minutes, and switch on if the model turns up."""
        def run():
            end = time.monotonic() + BOOT_RETRY_FOR
            while time.monotonic() < end:
                time.sleep(BOOT_RETRY_SECONDS)
                result = self.check()
                if result == "unreachable":
                    continue
                if result == "ready":
                    self.say(f"[notes] Ollama is up: meaning search on ({self.model}), indexing in the background")
                    if self._want is not None:
                        self.schedule(self._want)
                else:
                    self.say(f"[notes] keyword search only: Ollama doesn't have {self.model} "
                             f"(ollama pull {self.model}, then restart Stella, for meaning search)")
                return
        threading.Thread(target=run, daemon=True, name="semantic-wait").start()

    # ------------------------------------------------------------------ building

    def _text(self, chunk) -> str:
        title = chunk.note.title
        return f"{self.doc_prefix}{title}\n{chunk.text}"[:MAX_CHARS]

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()

    def schedule(self, chunks: list) -> None:
        """The notes changed (or it's boot): cover these sections. Returns right away."""
        self._want = chunks
        if not self.enabled:
            return
        with self._jobs:
            self._idle.clear()
            self._wake.set()
            self._start()

    def _start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, daemon=True, name="semantic-index")
            self._thread.start()

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """For tests and scripts: wait for the background build to finish."""
        return self._idle.wait(timeout)

    def _run(self) -> None:
        while True:                              # a daemon thread: it sleeps here between jobs
            self._wake.wait()
            self._wake.clear()
            chunks = self._want
            if chunks is not None:
                try:
                    self._build(chunks)
                    self._failed_at = 0.0
                except EmbedError as e:
                    self._failed_at = time.monotonic()
                    self._warn(f"couldn't index notes ({e}); will try again in a minute")
                except Exception as e:           # never let a surprise take the thread (or Stella) down
                    self._failed_at = time.monotonic()
                    self._warn(f"couldn't index notes ({type(e).__name__}: {e}); will try again in a minute")
            with self._jobs:
                if not self._wake.is_set():
                    self._idle.set()

    def _build(self, chunks: list) -> None:
        texts = {}
        for c in chunks:
            t = self._text(c)
            texts.setdefault(self._key(t), t)
        with self._lock:
            missing = [k for k in texts if k not in self.cache.vectors]
        cached = len(texts) - len(missing)
        done = 0
        for i in range(0, len(missing), BATCH):
            if self._want is not chunks and self._wake.is_set():
                break                             # the notes changed again mid-build: start over with the new list
            keys = missing[i:i + BATCH]
            mat = self.embedder.embed([texts[k] for k in keys])
            with self._lock:
                self.cache.add(keys, mat)
                self._version += 1
            done += len(keys)
            if (i // BATCH) % 10 == 9:
                self.cache.save()                 # a big first build survives being closed halfway
        finished = done == len(missing)
        if finished:
            with self._lock:
                self.cache.save(keep=set(texts))
                self._version += 1
        elif done:
            self.cache.save()
        self.stats = {"sections": len(texts), "cached": cached, "embedded": done}
        if finished and self._warned:
            self._warned = False
            self.say("[notes] meaning search is back")
        if finished and not self.ready:
            self.ready = True
            new = f", {done} new" if done else ""
            self.say(f"[notes] meaning search ready: {len(texts)} sections ({cached} from cache{new})")

    # ------------------------------------------------------------------ searching

    def _warn(self, msg: str) -> None:
        if not self._warned:
            self._warned = True
            self.say(f"[notes] meaning search paused: {msg}. Keyword search still works.")

    def _query_vector(self, query: str) -> np.ndarray | None:
        q = query.strip()
        if q in self._queries:
            self._queries.move_to_end(q)
            return self._queries[q]
        if time.monotonic() < self._query_paused_until:
            return None
        try:
            vec = self.embedder.embed([self.query_prefix + q], quick=True)[0]
        except EmbedError as e:
            self._query_paused_until = time.monotonic() + QUERY_PAUSE_SECONDS
            self._warn(str(e))
            return None
        self._queries[q] = vec
        while len(self._queries) > 64:
            self._queries.popitem(last=False)
        return vec

    def _matrix(self, chunks: list):
        """Row numbers (into chunks) and their embeddings as one float32 matrix, remembered until the
        notes or the cache change."""
        with self._lock:
            view = self._view
            if view is not None and view[0] is chunks and view[1] == self._version:
                return view[2], view[3]
            rows, vecs = [], []
            for i, c in enumerate(chunks):
                v = self.cache.vectors.get(self._key(self._text(c)))
                if v is not None:
                    rows.append(i)
                    vecs.append(v)
            dim = self.cache.dim or 1
            mat = np.stack(vecs).astype(np.float32, copy=False) if vecs else np.zeros((0, dim), np.float32)
            rows = np.asarray(rows, dtype=np.int64)
            self._view = (chunks, self._version, rows, mat)
            return rows, mat

    def rank(self, query: str, chunks: list, top: int = SEM_TOP) -> list[tuple[int, float]] | None:
        """[(chunk number, similarity)] best first, only those at least min_score alike. None when
        meaning search can't help this time (off, still building, or Ollama trouble): keyword only."""
        if not self.enabled or not chunks or not query.strip():
            return None
        if self._failed_at and time.monotonic() - self._failed_at > RETRY_SECONDS and self._idle.is_set():
            self._failed_at = time.monotonic()   # an index build failed a while ago: try it again, once a minute
            self.schedule(chunks)
        if not self.ready:
            return None
        try:
            rows, mat = self._matrix(chunks)
            if not len(rows):
                return None
            q = self._query_vector(query)
            if q is None or q.shape[0] != mat.shape[1]:
                return None
            sims = mat @ q
            n = min(top, len(sims))
            best = np.argpartition(-sims, n - 1)[:n] if n < len(sims) else np.arange(len(sims))
            best = best[np.argsort(-sims[best], kind="stable")]
            self._warned_ok()
            return [(int(rows[j]), float(sims[j])) for j in best if sims[j] >= self.min_score]
        except Exception as e:                   # never let meaning search break a search
            self._warn(f"{type(e).__name__}: {e}")
            return None

    def _warned_ok(self) -> None:
        if self._warned and not self._failed_at:
            self._warned = False
            self.say("[notes] meaning search is back")


def fuse(bm25: list[tuple[int, float]], semantic: list[tuple[int, float]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: each list gives 1/(k + rank) to its items, and the totals decide. A
    section both searches like beats one only one of them likes. Ties go to the better keyword match
    (your exact words are the stronger hint), then to the closer meaning."""
    score: dict[int, float] = {}
    kw_rank = {i: r for r, (i, _) in enumerate(bm25, 1)}
    sim = {i: s for i, s in semantic}
    for i, r in kw_rank.items():
        score[i] = score.get(i, 0.0) + 1.0 / (k + r)
    for rank, (i, _) in enumerate(semantic, 1):
        score[i] = score.get(i, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda x: (-round(x[1], 12), kw_rank.get(x[0], math.inf),
                                                -sim.get(x[0], -math.inf)))


def build_semantic(knowledge_cfg: dict | None, llm_cfg: dict | None, cache_dir: Path | None,
                   say=print) -> tuple[SemanticIndex | None, str]:
    """For main's boot: (the index or None, the one line to print about it, or "")."""
    s = semantic_settings(knowledge_cfg, llm_cfg)
    model, mode = s["model"], s["mode"]
    if mode == "off" or (mode == "auto" and not s["ollama"]):
        return None, ""                           # off, or the brain isn't Ollama: keyword search as before
    idx = SemanticIndex(OllamaEmbedder(s["url"], model, keep_alive=s["keep_alive"]), cache_dir,
                        min_score=s["min_score"], say=say)
    result = idx.check()
    if result == "ready":
        return idx, (f"meaning search on ({model} in Ollama; indexing in the background, "
                     "keyword search until it's ready)")
    if result == "missing":
        if mode == "on":
            return None, (f"knowledge.semantic is on, but Ollama doesn't have {model}. Run: ollama pull {model} "
                          "and restart Stella. Keyword search until then.")
        return None, (f"keyword search. For meaning search too (finds notes by what they mean, not just "
                      f"their words): ollama pull {model}, then restart Stella")
    # Not answering yet: keep looking in the background for a few minutes.
    if mode == "on":
        line = (f"knowledge.semantic is on, but Ollama isn't answering at {s['url']}. Keyword search for now; "
                "meaning search starts by itself if Ollama shows up in the next few minutes.")
    else:
        line = "keyword search for now (Ollama isn't answering yet; meaning search starts if it shows up)"
    return idx, line
