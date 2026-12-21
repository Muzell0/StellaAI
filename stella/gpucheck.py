"""Boot check: is something else hogging the GPU?

Stella's brain, ears, and (with Chatterbox) voice all share one GPU. If another AI app is holding
a model in GPU memory (KoboldCpp, LM Studio...), Windows quietly spills the overflow into system
RAM and everything slows to a crawl (3 words a second instead of 50). This names the culprits at
boot so you can close them.
"""

from __future__ import annotations

import shutil
import subprocess

# Programs that keep big models (or video buffers) in GPU memory, and what they are.
GPU_HOGS = {
    "koboldcpp": "KoboldCpp (SillyTavern's model)",
    "lm studio": "LM Studio",
    "lmstudio": "LM Studio",
    "text-generation-webui": "text-generation-webui",
    "comfyui": "ComfyUI",
    "stable diffusion": "Stable Diffusion",
    "sd.webui": "Stable Diffusion",
    "jan.exe": "Jan",
    "gpt4all": "GPT4All",
    "medal": "Medal (instant replay recording)",
    "wallpaper64": "Wallpaper Engine",
    "wallpaper32": "Wallpaper Engine",
}


def gpu_memory_mb() -> tuple[int, int] | None:
    """(used, total) in MB for the first NVIDIA GPU, or None if we can't tell."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        used, total = (int(float(x)) for x in out.split(","))
        return used, total
    except Exception:
        return None


def ollama_loaded_mb(base_url: str = "http://127.0.0.1:11434") -> int:
    """GPU memory Ollama is holding for already-loaded models (Stella's own brain from a recent run)."""
    try:
        import httpx
        r = httpx.get(base_url.rstrip("/").removesuffix("/v1") + "/api/ps", timeout=2.0)
        return int(sum(m.get("size_vram", 0) for m in r.json().get("models", [])) / (1024 * 1024))
    except Exception:
        return 0


def brain_on_gpu(base_url: str, model: str) -> float | None:
    """How much of the loaded model Ollama fit on the GPU (1.0 = all of it), or None if unknown."""
    try:
        import httpx
        r = httpx.get(base_url.rstrip("/").removesuffix("/v1") + "/api/ps", timeout=2.0)
        for m in r.json().get("models", []):
            if not model or m.get("name", "").split(":")[0] == model.split(":")[0]:
                size, vram = m.get("size", 0), m.get("size_vram", 0)
                return (vram / size) if size else None
    except Exception:
        pass
    return None


def running_hogs(names: list[str] | None = None) -> list[str]:
    """Friendly names of GPU-hungry programs that are running right now."""
    if names is None:
        try:
            import psutil
            names = [(p.info.get("name") or "") for p in psutil.process_iter(["name"])]
        except Exception:
            return []
    found = []
    for n in names:
        low = n.lower()
        for key, label in GPU_HOGS.items():
            if key in low and label not in found:
                found.append(label)
    return found


def report(say=print, names: list[str] | None = None, mem: tuple[int, int] | None = None,
           ollama_mb: int | None = None, base_url: str = "http://127.0.0.1:11434") -> None:
    hogs = running_hogs(names)
    mem = mem if mem is not None else gpu_memory_mb()
    if mem:
        used, total = mem
        # Ollama keeps her brain loaded for a while after the last run. That's hers, not someone else's.
        mine = ollama_mb if ollama_mb is not None else ollama_loaded_mb(base_url)
        others = max(0, used - mine)
        line = f"[boot] GPU memory: {others / 1024:.1f} of {total / 1024:.1f} GB used by other programs"
        if mine:
            line += f" (plus {mine / 1024:.1f} GB: her brain, still loaded from last time)"
        say(line + (" (tight!)" if others > total * 0.25 else ""))
    if hogs:
        say(f"[boot] heads up: {', '.join(hogs)} {'is' if len(hogs) == 1 else 'are'} running and using GPU memory. "
            "Close what you can, or Stella will be slow.")


# ---------------------------------------------------------------- picking her brain to fit the GPU
# llm.model: auto picks from these by graphics memory, like Kelpie does. Each needs room for itself,
# its 8k conversation, Whisper and Kokoro (Chatterbox needs ~3 GB more: pick a model by hand then).
BRAIN_TIERS = [            # (at least this many MB of graphics memory, model)
    (15500, "qwen3:14b"),  # 16 GB cards and up: smarter, still all on the GPU
    (9500, "qwen3:8b"),    # 10-12 GB cards (Angelo's RTX 4080 Laptop): the tested default
    (5500, "qwen3:4b"),    # 6-8 GB cards
    (0, "qwen3:4b"),       # smaller cards: still the 4B; part of it runs on the CPU
]
UNKNOWN_GPU_BRAIN = "qwen3:8b"   # no Nvidia card to measure (AMD, Intel, or none): the old default


def pick_brain(total_mb: int | None) -> str:
    """The model for a GPU with `total_mb` of memory (None = couldn't tell)."""
    if total_mb is None:
        return UNKNOWN_GPU_BRAIN
    return next(model for floor, model in BRAIN_TIERS if total_mb >= floor)


def downloaded_models(base_url: str = "http://127.0.0.1:11434") -> list[str] | None:
    """Models Ollama has, or None if it isn't answering."""
    try:
        import httpx
        r = httpx.get(base_url.rstrip("/").removesuffix("/v1") + "/api/tags", timeout=2.0)
        return [m.get("name", "") for m in r.json().get("models", [])]
    except Exception:
        return None


def resolve_brain(llm_cfg: dict) -> str:
    """llm.model, with "auto" turned into a real model: the one that fits this GPU, or, if that
    isn't downloaded yet but another of her tier models is, that one (so she still starts)."""
    model = str(llm_cfg.get("model") or "auto")
    if model.lower() != "auto":
        return model
    mem = gpu_memory_mb()
    want = pick_brain(mem[1] if mem else None)
    have = downloaded_models(llm_cfg.get("base_url", "http://127.0.0.1:11434"))
    if have is None or want in have:
        return want
    for _, other in BRAIN_TIERS + [(0, UNKNOWN_GPU_BRAIN)]:
        if other in have:
            return other
    return want


if __name__ == "__main__":
    # The installer asks this which brain to download: python -m stella.gpucheck --pick-brain
    import sys
    if "--pick-brain" in sys.argv:
        mem = gpu_memory_mb()
        print(pick_brain(mem[1] if mem else None))
