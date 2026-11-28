"""Loads settings.

    config.yaml         shared defaults, committed to git
    config.local.yaml   YOUR overrides (vault paths, mic numbers, etc.), gitignored, never pushed

Anything in config.local.yaml replaces the matching setting in config.yaml, so it only needs
the lines you want to change. Start from config.local.example.yaml.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
SECTIONS = ("assistant", "llm", "stt", "audio", "tts", "wake", "vad", "tools", "knowledge", "web", "debug")


def _merge(base: dict, override: dict) -> dict:
    """Deep merge: nested dicts combine, everything else (lists included) is replaced."""
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _read(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(path: str | Path | None = None, local: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    cfg = _read(cfg_path)

    local_path = Path(local) if local else cfg_path.with_name("config.local.yaml")
    if not local_path.is_absolute():
        local_path = ROOT / local_path
    if local_path.exists():
        cfg = _merge(cfg, _read(local_path))

    # Make sure every section exists so code can do cfg["audio"].get(...) safely.
    for section in SECTIONS:
        if not isinstance(cfg.get(section), dict):
            cfg[section] = {}
    return cfg
