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
