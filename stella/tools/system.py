"""PC stats: "Stella, how's my PC doing?" / "how hot is my GPU?" """

from __future__ import annotations

import shutil
import subprocess
import sys
import time

from . import tool


def _gpu() -> list[str]:
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
    except Exception:
        return []
    lines = []
    for row in out.strip().splitlines():
        parts = [p.strip() for p in row.split(",")]
        if len(parts) < 5:
            continue
        name, temp, util, used, total = parts[:5]
        power = parts[5] if len(parts) > 5 else ""
        line = f"GPU {name}: {temp} C, {util}% busy, VRAM {float(used) / 1024:.1f} of {float(total) / 1024:.1f} GB used"
        if power and power not in ("[N/A]", "N/A"):
            line += f", drawing {float(power):.0f} watts"
        lines.append(line)
    return lines


@tool(
    "pc_stats",
    "Check how his computer is doing right now: CPU and RAM usage, GPU temperature and usage, "
    "VRAM, disk space, battery, and uptime.",
)
def pc_stats(ctx) -> str:
    try:
        import psutil
    except ImportError:
        return "error: psutil isn't installed (pip install psutil)"

    lines = []
    cpu = psutil.cpu_percent(interval=0.4)
    lines.append(f"CPU: {cpu:.0f}% busy across {psutil.cpu_count()} threads")
    mem = psutil.virtual_memory()
    lines.append(f"RAM: {mem.used / 1024**3:.1f} of {mem.total / 1024**3:.1f} GB used ({mem.percent:.0f}%)")
    lines += _gpu()
    try:
        disk = psutil.disk_usage("C:\\" if sys.platform == "win32" else "/")
        lines.append(f"Main drive: {disk.free / 1024**3:.0f} GB free of {disk.total / 1024**3:.0f} GB")
    except Exception:
        pass
    try:
        bat = psutil.sensors_battery()
    except Exception:
        bat = None
    if bat is not None:
        lines.append(f"Battery: {bat.percent:.0f}%, " + ("plugged in" if bat.power_plugged else "on battery"))
    up = time.time() - psutil.boot_time()
    lines.append(f"Uptime: {int(up // 3600)} hours {int(up % 3600 // 60)} minutes")
    lines.append("(CPU temperature isn't available on Windows without extra software.)")
    return "\n".join(lines)
