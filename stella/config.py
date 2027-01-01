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
SECTIONS = ("assistant", "llm", "stt", "audio", "tts", "wake", "vad", "tools", "knowledge", "web", "tray", "remote", "debug", "attachments")


def _merge(base: dict, override: dict) -> dict:
    """Deep merge: nested dicts combine, everything else (lists included) is replaced."""
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        elif value is None and isinstance(out.get(key), dict):
            continue        # "llm:" with everything under it commented out: keep the defaults
        elif isinstance(out.get(key), dict):
            # A section turned into a plain value ("llm: qwen3"): that would silently throw away every
            # default under it, so keep the defaults and say what's wrong.
            print(f"[config] '{key}' in config.local.yaml should be a section with settings indented under "
                  f"it, not '{value}'. Ignoring it and using the defaults for {key}.")
        else:
            out[key] = value
    return out


class ConfigError(Exception):
    """A config file that can't be read, explained in plain words."""


def _read(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None) or getattr(e, "context_mark", None)
        where = f" on line {mark.line + 1}" if mark is not None else ""
        raise ConfigError(
            f"{path.name} has a formatting problem{where}.\n"
            "  YAML is picky about spaces: settings under a section (like tts:) need the same number of\n"
            "  spaces in front, use spaces not tabs, and every name needs a colon after it.\n"
            f"  ({str(e).splitlines()[0]})") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name} should be a list of settings like 'tts:' and 'llm:', but it isn't.")
    return data


def local_path_for(path: str | Path | None = None, local: str | Path | None = None) -> Path:
    """Where config.local.yaml is for a given config file (the same rule load_config uses)."""
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    local_path = Path(local) if local else cfg_path.with_name("config.local.yaml")
    return local_path if local_path.is_absolute() else ROOT / local_path


def read_local(path: str | Path | None = None, local: str | Path | None = None) -> dict:
    """Only what config.local.yaml itself says ({} if there's none or it can't be read). Used to tell a
    setting he wrote by hand from a default, like llm.model (stella/models.py). Never writes anything."""
    try:
        p = local_path_for(path, local)
        return _read(p) if p.exists() else {}
    except (ConfigError, OSError):
        return {}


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
