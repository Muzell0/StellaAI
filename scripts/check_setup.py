"""Checks that everything Stella needs is installed and working.

    python scripts/check_setup.py           check everything
    python scripts/check_setup.py --speak   also play a test line with the TTS voice
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import stella.quiet  # noqa: E402,F401  (silences harmless library warnings)

OK, WARN, FAIL = "[ OK ]", "[WARN]", "[FAIL]"


def check_python() -> None:
    v = sys.version_info
    status = OK if (3, 10) <= (v.major, v.minor) <= (3, 12) else WARN
    print(f"{status} Python {v.major}.{v.minor}.{v.micro}"
          + ("" if status == OK else "  (3.11 recommended; Kokoro may not install on 3.13+)"))


def check_imports() -> None:
    for mod in ("numpy", "sounddevice", "faster_whisper", "openai", "httpx", "yaml", "dotenv", "kokoro", "pyttsx3", "silero_vad", "openwakeword", "psutil"):
        try:
            importlib.import_module(mod)
            print(f"{OK} import {mod}")
        except Exception as e:
            print(f"{FAIL} import {mod}: {e}")


def check_gpu() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            print(f"{OK} PyTorch CUDA: {torch.cuda.get_device_name(0)} (torch {torch.__version__})")
        else:
            print(f"{WARN} PyTorch installed but no CUDA (torch {torch.__version__}). Reinstall with the CUDA index URL from the README.")
    except ImportError:
        print(f"{WARN} PyTorch not installed")
    try:
        import ctranslate2
        n = ctranslate2.get_cuda_device_count()
        print(f"{OK if n else WARN} faster-whisper sees {n} CUDA device(s)")
    except Exception as e:
        print(f"{FAIL} ctranslate2: {e}")


def check_audio() -> None:
    try:
        import sounddevice as sd
        default_in, default_out = sd.default.device
        print(f"{OK} audio devices (default input={default_in}, output={default_out}):")
        for i, d in enumerate(sd.query_devices()):
            kinds = []
            if d["max_input_channels"] > 0:
                kinds.append("IN")
            if d["max_output_channels"] > 0:
                kinds.append("OUT")
            print(f"       {i:>3}  {'/'.join(kinds):<6} {d['name']}")
        print("       -> put a number in config.yaml (audio.input_device / output_device) to pick one")
    except Exception as e:
        print(f"{FAIL} sounddevice: {e}")


def check_llm() -> None:
    from stella.config import load_config
    cfg = load_config()["llm"]
    try:
        from openai import OpenAI
        client = OpenAI(base_url=cfg.get("base_url"), api_key=cfg.get("api_key", "local"))
        models = [m.id for m in client.models.list().data]
        print(f"{OK} LLM server at {cfg.get('base_url')} is up")
        want = cfg.get("model")
        if want in models:
            print(f"{OK} model '{want}' is available")
        else:
            print(f"{WARN} model '{want}' not found. Server has: {', '.join(models) or '(none)'}")
            print(f"       -> for Ollama run: ollama pull {want}")
    except Exception as e:
        print(f"{FAIL} can't reach LLM at {cfg.get('base_url')}: {e}")
        print("       -> start Ollama (or KoboldCpp) first")


def check_speak() -> None:
    from stella.config import load_config
    from stella.speak import Speaker
    cfg = load_config()
    try:
        s = Speaker(cfg["tts"], cfg["audio"])
        s.say("Systems check complete. I can hear you, and now you can hear me.")
        s.wait()
        print(f"{OK} TTS engine '{cfg['tts'].get('engine')}' spoke")
    except Exception as e:
        print(f"{FAIL} TTS: {e}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--speak", action="store_true", help="play a test line through the TTS")
    args = parser.parse_args()

    print("\n=== Stella setup check ===\n")
    check_python()
    check_imports()
    check_gpu()
    check_audio()
    check_llm()
    if args.speak:
        check_speak()
    print()


if __name__ == "__main__":
    main()
