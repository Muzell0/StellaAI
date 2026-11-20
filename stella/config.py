"""Loads config.yaml so the rest of the code can just ask for settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    # Make sure every section exists so code can do cfg["audio"].get(...) safely.
    for section in ("assistant", "llm", "stt", "audio", "tts", "debug"):
        cfg.setdefault(section, {})
    return cfg
