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


def report(say=print, names: list[str] | None = None, mem: tuple[int, int] | None = None) -> None:
    hogs = running_hogs(names)
    mem = mem if mem is not None else gpu_memory_mb()
    if mem:
        used, total = mem
        free = total - used
        line = f"[boot] GPU memory: {used / 1024:.1f} of {total / 1024:.1f} GB already in use before Stella loads"
        say(line + (" (tight!)" if free < total * 0.6 else ""))
    if hogs:
        say(f"[boot] heads up: {', '.join(hogs)} {'is' if len(hogs) == 1 else 'are'} running and using GPU memory. "
            "Close what you can, or Stella will be slow.")
