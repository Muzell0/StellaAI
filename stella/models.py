"""The model picker: which brains are installed, which fit the graphics card, and switching between them.

Nothing here ever downloads or deletes a model. It only reads what the LLM server already has:

- Ollama (llm.provider ollama, the default): /api/tags for the list, /api/show for what each model can
  do (tools, vision, thinking, embedding). Older Ollama without "capabilities" falls back to name hints.
- OpenAI-style servers (KoboldCpp, LM Studio, llama.cpp): /v1/models. They don't say how big a model is,
  so the fit is "unknown" there.

Every lookup has a short timeout, and a server that's down or answers oddly gives an empty list plus a
plain reason. Nothing in here raises into the caller.

His pick from the page is saved in <data folder>/settings.json (key "llm_model") so it survives a
restart. Which model she boots with (see startup_model):

    1. llm.model in config.local.yaml, if it's set there (his hand-written choice always wins)
    2. otherwise his saved pick from the page
    3. otherwise llm.model from config.yaml (auto = the Qwen3 that fits the graphics card)

config.local.yaml is never rewritten.
"""

from __future__ import annotations

from stella import busy

import json
import os
import re
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

SETTINGS_FILE = "settings.json"
SETTINGS_KEY = "llm_model"
LIST_TIMEOUT = 3.0          # seconds for the model list
SHOW_TIMEOUT = 2.0          # seconds for each model's details
DEFAULT_RESERVE_MB = 2500   # room kept for her ears (Whisper), voice (Kokoro) and the conversation itself
LAPTOP_12GB_MB = 12288

FITS, TIGHT, TOO_BIG, UNKNOWN = "fits", "tight", "too_big", "unknown"

# Name hints, only used when the server doesn't say what a model can do.
_VISION_HINTS = ("llava", "bakllava", "qwen2.5vl", "qwen2.5-vl", "qwen2-vl", "qwen-vl", "qwen3-vl", "gemma3",
                 "llama3.2-vision", "minicpm-v", "moondream", "granite3.2-vision", "llama4", "mistral-small3.1",
                 "mistral-small3.2", "pixtral")
_NOT_VISION = ("gemma3:1b", "gemma3:270m", "gemma3-1b")   # the smallest Gemma 3s are text only
_EMBED_HINTS = ("embed", "nomic-bert", "bge-", "bge:", "all-minilm", "paraphrase-multilingual", "granite-embedding")
_THINK_HINTS = ("qwen3", "deepseek-r1", "qwq", "magistral", "gpt-oss", "phi4-reasoning")
_TOOL_HINTS = ("qwen3", "qwen2.5", "llama3.1", "llama3.2", "llama3.3", "llama4", "mistral", "mixtral",
               "command-r", "hermes3", "firefunction", "granite3", "gpt-oss", "phi4-mini", "smollm2")
_EMBED_FAMILIES = {"bert", "nomic-bert", "xlm-roberta"}

# A short, curated shopping list. Sizes are Ollama's download sizes (Q4), used for the fit check.
SUGGESTIONS = [
    {"name": "qwen3:8b", "size_gb": 5.2, "why": "Her tested default: fast, smart, good with tools.",
     "vision": False},
    {"name": "qwen3:14b", "size_gb": 9.3, "why": "Smarter, but needs a 16 GB card to stay all on the GPU.",
     "vision": False},
    {"name": "gemma3:12b", "size_gb": 8.1, "why": "Can see pictures you attach. Good all-rounder.",
     "vision": True},
    {"name": "llama3.2-vision:11b", "size_gb": 7.8, "why": "Reads pictures and screenshots well.",
     "vision": True},
    {"name": "qwen3:4b", "size_gb": 2.6, "why": "Small and quick; leaves room for a bigger voice.",
     "vision": False},
    {"name": "gemma3:4b", "size_gb": 3.3, "why": "Small and quick, and it can see pictures too.",
     "vision": True},
]


# ---------------------------------------------------------------------- addresses

def ollama_root(base_url: str) -> str:
    """Ollama's own address from llm.base_url, the way brain.py works it out: /v1 dropped, and
    localhost turned into 127.0.0.1 (localhost costs ~2 s on Windows while IPv6 fails)."""
    url = (base_url or "http://127.0.0.1:11434/v1").rstrip("/").replace("://localhost", "://127.0.0.1")
    return url[: -len("/v1")] if url.endswith("/v1") else url


def openai_root(base_url: str) -> str:
    """The OpenAI-style address from llm.base_url (ends in /v1 when the server uses it)."""
    return (base_url or "http://127.0.0.1:11434/v1").rstrip("/").replace("://localhost", "://127.0.0.1")


def provider_of(llm_cfg: dict) -> str:
    """ollama or openai, with auto worked out like Brain does (port 11434 = Ollama)."""
    provider = str(llm_cfg.get("provider", "auto") or "auto").lower()
    if provider == "auto":
        return "ollama" if ":11434" in openai_root(llm_cfg.get("base_url", "")) else "openai"
    return provider


# ---------------------------------------------------------------------- graphics memory

def vram_info(base_url: str = "http://127.0.0.1:11434", mem: tuple[int, int] | None = None,
              ollama_mb: int | None = None) -> dict | None:
    """{"total_mb", "used_mb", "free_mb", "ollama_mb"} for the first Nvidia card, or None if we can't tell.

    free_mb counts what Ollama is already holding for her brain as free, since switching models hands
    that memory back. mem and ollama_mb are for tests (otherwise nvidia-smi and Ollama are asked)."""
    from . import gpucheck

    mem = mem if mem is not None else gpucheck.gpu_memory_mb()
    if not mem:
        return None
    used, total = mem
    mine = ollama_mb if ollama_mb is not None else gpucheck.ollama_loaded_mb(ollama_root(base_url))
    others = max(0, used - mine)
    return {"total_mb": int(total), "used_mb": int(used), "free_mb": int(max(0, total - others)),
            "ollama_mb": int(mine)}


def need_mb(size_bytes: int, reserve_mb: int = DEFAULT_RESERVE_MB) -> int:
    """Rough graphics memory a model needs: its file, ~15% more for the runtime, plus the reserve for her
    conversation, ears and voice. Matches gpucheck's tiers: qwen3:8b fits 10-12 GB, qwen3:14b wants 16 GB."""
    return int(size_bytes / (1024 * 1024) * 1.15) + int(reserve_mb)


def fit_verdict(size_bytes: int | None, vram: dict | None, reserve_mb: int = DEFAULT_RESERVE_MB) -> tuple[str, str]:
    """(verdict, plain note). fits = room to spare right now; tight = fits the card, but only just, or only
    once other programs let go of graphics memory; too_big = part of it would run on the CPU (slow)."""
    if not size_bytes or not vram or not vram.get("total_mb"):
        return UNKNOWN, "Can't tell (no size, or no Nvidia card to measure)."
    need = need_mb(size_bytes, reserve_mb)
    total, free = vram["total_mb"], vram.get("free_mb", vram["total_mb"])
    gb = need / 1024
    if need <= free * 0.9:
        return FITS, f"Needs about {gb:.1f} GB; fits on the GPU."
    if need <= total:
        if need > free:
            return TIGHT, f"Needs about {gb:.1f} GB; fits once other programs free up graphics memory."
        return TIGHT, f"Needs about {gb:.1f} GB; fits, but only just."
    return TOO_BIG, f"Needs about {gb:.1f} GB, more than the {total / 1024:.0f} GB card: part would run on the CPU (slow)."


# ---------------------------------------------------------------------- models

@dataclass
class ModelInfo:
    name: str
    source: str = "ollama"              # ollama / openai
    size_bytes: int = 0
    family: str = ""
    parameter_size: str = ""
    quantization: str = ""
    modified: str = ""
    capabilities: dict = field(default_factory=dict)   # tools / vision / thinking / embedding: bool
    capabilities_from: str = "guess"    # server (Ollama said so) or guess (from the name)
    is_chat: bool = True
    fit: str = UNKNOWN
    fit_note: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["size_gb"] = round(self.size_bytes / 1024 ** 3, 1) if self.size_bytes else None
        return d


def _has(name: str, hints) -> bool:
    low = name.lower()
    return any(h in low for h in hints)


def guess_capabilities(name: str, family: str = "") -> dict:
    """What a model can probably do, from its name alone (the fallback for older servers)."""
    low = name.lower()
    embedding = _has(low, _EMBED_HINTS) or family.lower() in _EMBED_FAMILIES
    vision = (not embedding and _has(low, _VISION_HINTS) and not _has(low, _NOT_VISION))
    return {"tools": not embedding and _has(low, _TOOL_HINTS),
            "vision": vision,
            "thinking": not embedding and _has(low, _THINK_HINTS),
            "embedding": embedding}


def _from_server_caps(caps: list[str]) -> dict:
    caps = {str(c).lower() for c in caps}
    embedding = "embedding" in caps and "completion" not in caps
    return {"tools": "tools" in caps, "vision": "vision" in caps, "thinking": "thinking" in caps,
            "embedding": embedding}


def _show(client: httpx.Client, root: str, name: str) -> dict | None:
    try:
        r = client.post(root + "/api/show", json={"model": name}, timeout=SHOW_TIMEOUT)
        if r.status_code >= 400:
            return None
        data = r.json()
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _reason(e: Exception, where: str) -> str:
    if isinstance(e, httpx.TimeoutException):
        return f"{where} took too long to answer. Is it busy loading a model?"
    if isinstance(e, httpx.ConnectError):
        return f"couldn't reach {where}. Is it running?"
    if isinstance(e, (ValueError, KeyError, TypeError, AttributeError)):
        return f"{where} answered in a way that isn't a model list. Check llm.provider and llm.base_url."
    return f"couldn't ask {where} for its models ({type(e).__name__}: {e})"


def _ollama_models(base_url: str, client: httpx.Client, details: bool) -> tuple[list[ModelInfo], str]:
    root = ollama_root(base_url)
    try:
        r = client.get(root + "/api/tags", timeout=LIST_TIMEOUT)
        if r.status_code >= 400:
            return [], f"Ollama answered {r.status_code} for its model list."
        raw = r.json().get("models") or []
    except Exception as e:
        return [], _reason(e, "Ollama")
    out = []
    for m in raw:
        if not isinstance(m, dict) or not (m.get("name") or m.get("model")):
            continue
        d = m.get("details") or {}
        name = str(m.get("name") or m.get("model"))
        out.append(ModelInfo(name=name, source="ollama", size_bytes=int(m.get("size") or 0),
                             family=str(d.get("family") or ""), parameter_size=str(d.get("parameter_size") or ""),
                             quantization=str(d.get("quantization_level") or ""), modified=str(m.get("modified_at") or "")))
    if details and out:
        with ThreadPoolExecutor(max_workers=min(4, len(out))) as pool:
            shows = list(pool.map(lambda mi: _show(client, root, mi.name), out))
    else:
        shows = [None] * len(out)
    for mi, show in zip(out, shows):
        caps = (show or {}).get("capabilities")
        if isinstance(caps, list) and caps:
            mi.capabilities, mi.capabilities_from = _from_server_caps(caps), "server"
        else:
            mi.capabilities = guess_capabilities(mi.name, mi.family)
        mi.is_chat = not mi.capabilities.get("embedding")
    return out, ""


def _openai_models(base_url: str, api_key: str, client: httpx.Client) -> tuple[list[ModelInfo], str]:
    try:
        r = client.get(openai_root(base_url) + "/models", timeout=LIST_TIMEOUT,
                       headers={"Authorization": f"Bearer {api_key or 'local'}"})
        if r.status_code >= 400:
            return [], f"the LLM server answered {r.status_code} for its model list."
        raw = r.json().get("data") or []
    except Exception as e:
        return [], _reason(e, "the LLM server")
    out = []
    for m in raw:
        mid = str((m or {}).get("id") or "") if isinstance(m, dict) else ""
        if not mid:
            continue
        caps = guess_capabilities(mid)
        out.append(ModelInfo(name=mid, source="openai", capabilities=caps, is_chat=not caps["embedding"]))
    return out, ""


def installed_models(llm_cfg: dict, *, details: bool = True, client: httpx.Client | None = None
                     ) -> tuple[list[ModelInfo], str]:
    """Every model the server has (chat and embedding), and "" or a plain reason it couldn't say."""
    own = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(LIST_TIMEOUT, connect=2.0))
    try:
        if provider_of(llm_cfg) == "ollama":
            return _ollama_models(llm_cfg.get("base_url", ""), client, details)
        return _openai_models(llm_cfg.get("base_url", ""), str(llm_cfg.get("api_key") or "local"), client)
    except Exception as e:        # belt and braces: never raise into the page
        return [], _reason(e, "the LLM server")
    finally:
        if own:
            client.close()


def installed_names(llm_cfg: dict) -> tuple[list[str] | None, str]:
    """Just the names (no per-model details), or (None, reason) if the server didn't answer."""
    models, reason = installed_models(llm_cfg, details=False)
    if reason:
        return None, reason
    return [m.name for m in models], ""


def _same_model(a: str, b: str) -> bool:
    """qwen3:8b matches qwen3:8b, and a bare name matches its :latest tag."""
    a, b = a.strip().lower(), b.strip().lower()
    return a == b or a + ":latest" == b or b + ":latest" == a


def find_installed(name: str, names: list[str]) -> str | None:
    """The installed name that `name` refers to, or None."""
    for n in names:
        if _same_model(name, n):
            return n
    return None


def list_models(llm_cfg: dict, current: str = "", *, vram: dict | None | bool = True,
                reserve_mb: int | None = None, client: httpx.Client | None = None) -> dict:
    """Everything the model picker shows. Never raises.

    {"ok": bool, "reason": str, "provider": "ollama" | "openai", "current": str,
     "vram": {"total_mb", "used_mb", "free_mb", "ollama_mb"} | None,
     "models": [chat models, as ModelInfo.to_dict(), biggest that fits first],
     "other": [embedding-only models, not for chatting],
     "vision_model": an installed model that can see pictures, or None}

    vram=True asks nvidia-smi; pass a dict (or None) to skip that (tests, or a cached value)."""
    reserve = int(reserve_mb if reserve_mb is not None else llm_cfg.get("vram_reserve_mb", DEFAULT_RESERVE_MB))
    provider = provider_of(llm_cfg)
    models, reason = installed_models(llm_cfg, client=client)
    if vram is True:
        try:
            vram = vram_info(llm_cfg.get("base_url", "")) if provider == "ollama" else None
        except Exception:
            vram = None
    vram = vram if isinstance(vram, dict) else None
    for m in models:
        m.fit, m.fit_note = fit_verdict(m.size_bytes, vram, reserve)
    order = {FITS: 0, TIGHT: 1, UNKNOWN: 2, TOO_BIG: 3}
    chat = sorted((m for m in models if m.is_chat), key=lambda m: (order[m.fit], -m.size_bytes, m.name))
    other = [m for m in models if not m.is_chat]
    if not reason and not chat:
        reason = ("no chat models installed yet. Pick one from the suggestions and run its ollama pull command."
                  if provider == "ollama" else "the LLM server lists no chat models.")
    return {"ok": bool(chat), "reason": reason, "provider": provider, "current": current, "vram": vram,
            "models": [m.to_dict() for m in chat], "other": [m.to_dict() for m in other],
            "vision_model": pick_vision_model(chat)}


def pick_vision_model(models: list[ModelInfo] | list[dict]) -> str | None:
    """The best installed model that can see pictures: one that fits first, then the smallest."""
    rows = [m.to_dict() if isinstance(m, ModelInfo) else m for m in models]
    seeing = [m for m in rows if (m.get("capabilities") or {}).get("vision") and m.get("is_chat", True)]
    if not seeing:
        return None
    order = {FITS: 0, TIGHT: 1, UNKNOWN: 2, TOO_BIG: 3}
    seeing.sort(key=lambda m: (order.get(m.get("fit", UNKNOWN), 2), m.get("size_bytes") or 0))
    return seeing[0]["name"]


def model_capabilities(llm_cfg: dict, name: str, client: httpx.Client | None = None) -> dict:
    """What one model can do: from Ollama's /api/show when it says, else from its name."""
    if provider_of(llm_cfg) == "ollama":
        own = client is None
        client = client or httpx.Client(timeout=httpx.Timeout(SHOW_TIMEOUT, connect=2.0))
        try:
            show = _show(client, ollama_root(llm_cfg.get("base_url", "")), name)
        finally:
            if own:
                client.close()
        caps = (show or {}).get("capabilities")
        if isinstance(caps, list) and caps:
            return _from_server_caps(caps)
        family = str(((show or {}).get("details") or {}).get("family") or "")
        return guess_capabilities(name, family)
    return guess_capabilities(name)


def suggestions(installed: list[str] | None = None, vram: dict | None = None,
                reserve_mb: int = DEFAULT_RESERVE_MB) -> list[dict]:
    """The curated list, each with its exact pull command, whether it fits a 12 GB laptop card, whether
    it fits this card (when we can tell), and whether it's already installed. Nothing is downloaded."""
    have = installed or []
    out = []
    for s in SUGGESTIONS:
        size = int(s["size_gb"] * 1024 ** 3)
        fit12 = fit_verdict(size, {"total_mb": LAPTOP_12GB_MB, "free_mb": LAPTOP_12GB_MB}, reserve_mb)[0]
        here = fit_verdict(size, vram, reserve_mb)[0] if vram else UNKNOWN
        out.append({**s, "command": f"ollama pull {s['name']}", "fits_12gb": fit12 != TOO_BIG,
                    "fit_here": here, "installed": find_installed(s["name"], have) is not None})
    return out


# ---------------------------------------------------------------------- his saved pick

_settings_lock = threading.Lock()


def _settings_path(data_dir) -> Path:
    return Path(data_dir) / SETTINGS_FILE


def read_settings(data_dir) -> dict:
    """<data folder>/settings.json, or {} if it's missing or broken (never raises)."""
    try:
        data = json.loads(_settings_path(data_dir).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@busy.marks_saving
def update_settings(data_dir, **changes: Any) -> dict:
    """Change some keys in settings.json and keep every other key (other parts of her may use it).
    A value of None removes the key. Written to a temp file first, so a crash can't leave half a file."""
    with _settings_lock:
        path = _settings_path(data_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = read_settings(data_dir)
        for k, v in changes.items():
            if v is None:
                data.pop(k, None)
            else:
                data[k] = v
        fd, tmp = tempfile.mkstemp(prefix=".settings-", suffix=".json", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp, path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return data


def saved_pick(data_dir) -> str:
    value = read_settings(data_dir).get(SETTINGS_KEY)
    return value.strip() if isinstance(value, str) else ""


def save_pick(data_dir, name: str | None) -> None:
    """Remember his pick (None or "" forgets it, so config.yaml decides again)."""
    update_settings(data_dir, **{SETTINGS_KEY: (name or "").strip() or None})


def startup_model(cfg: dict, data_dir, local_cfg: dict | None = None,
                  installed: Callable[[], list[str] | None] | None = None) -> tuple[str, str]:
    """(model, where it came from) for boot. Order: llm.model in config.local.yaml, then his saved pick,
    then config.yaml's llm.model (which may be auto; Brain and main resolve that as before).

    A saved pick that's no longer installed is skipped (with a note in the source string). If the server
    isn't answering, the saved pick is trusted, since we can't tell."""
    local_model = str(((local_cfg or {}).get("llm") or {}).get("model") or "").strip()
    if local_model:
        return local_model, "config.local.yaml"
    pick = saved_pick(data_dir)
    fallback = str((cfg.get("llm") or {}).get("model") or "auto")
    if pick:
        names = installed() if installed is not None else installed_names(cfg.get("llm") or {})[0]
        if names is None:
            return pick, "your pick on her page"
        real = find_installed(pick, names)
        if real:
            return real, "your pick on her page"
        return fallback, f"config.yaml (your pick {pick} isn't installed any more)"
    return fallback, "config.yaml"


def switch_model(brain, name: str, data_dir=None, *, warm: bool = True, save: bool = True) -> dict:
    """What the page calls when he picks a model: switch the brain, then remember the pick.
    Returns Brain.set_model's dict, plus "saved": bool."""
    result = brain.set_model(name, warm=warm)
    result["saved"] = False
    if result.get("ok") and save and data_dir is not None:
        try:
            save_pick(data_dir, result["model"])
            result["saved"] = True
        except OSError as e:
            result["reason"] = f"switched, but couldn't save the pick for next time ({e})"
    return result


_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}$")


def valid_name(name: str) -> bool:
    """A model name that looks like a model name (letters, digits, . _ : / @ + -)."""
    return bool(isinstance(name, str) and _TAG.match(name.strip()))
