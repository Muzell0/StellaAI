"""Audition voices for Stella: clone a bunch of seed voices with Chatterbox and hear each one.

    python scripts/voice_audition.py                     # every Kokoro voice as a seed (free, local)
    python scripts/voice_audition.py --voices af_heart bf_isabella
    python scripts/voice_audition.py --clip voices/designed.wav --clip voices/friend.wav   # your own clips

How it works: Kokoro reads a sassy paragraph in each of its voices (saved to voices/seeds/),
Chatterbox clones each one, and you hear the clone saying Stella lines. Chatterbox copies the
*delivery* of the seed, not just the sound, so a seed with attitude gives her attitude.

Found one you like? Put it in config.local.yaml:
    tts:
      engine: chatterbox
      chatterbox:
        voice_clip: voices/seeds/af_heart.wav

Your picks are saved to voice_test/audition/ in her data folder so you can replay them.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stella.paths import current as data_folder  # noqa: E402  (her data folder: %APPDATA%\Stella on Windows)

import stella.quiet  # noqa: E402,F401

from stella.config import load_config  # noqa: E402
from stella.text import voice_tags  # noqa: E402
from stella.voices import ChatterboxVoice, KokoroVoice, encode_wav  # noqa: E402

# Kokoro's female English voices (a = American, b = British).
KOKORO_VOICES = ["af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "af_nova", "af_river",
                 "af_jessica", "af_kore", "af_aoede", "af_alloy",
                 "bf_emma", "bf_isabella", "bf_alice", "bf_lily"]

# What each seed reads. Varied, a little sassy, ~12 seconds: gives Chatterbox a range to copy.
SEED_TEXT = ("Okay, so here's the thing. I'm not saying you're wrong. I'm just saying I've watched you "
             "make this exact call before, and it did not go great. But hey, it's your life. "
             "I'll be right here when it blows up, with snacks.")

LINES = [
    "Oh, leg day, huh? [chuckle] That's way better. Still, I'll be watching you.",
    "Hey. That sounds rough. Do you want to talk about it, or should I just keep you company?",
]


def make_seeds(names: list[str], out: Path, speed: float) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    pipes: dict[str, KokoroVoice] = {}
    made = []
    for name in names:
        path = out / f"{name}.wav"
        if path.exists():
            made.append(path)
            continue
        lang = name[0]  # a / b
        if lang not in pipes:
            pipes[lang] = KokoroVoice({"lang_code": lang, "voice": name, "speed": speed})
        k = pipes[lang]
        k.voice = name
        audio = k.synth(SEED_TEXT)
        if audio is None:
            print(f"  {name}: Kokoro made no audio, skipping")
            continue
        path.write_bytes(encode_wav(audio, k.sample_rate))
        print(f"  seed: {path.relative_to(ROOT)} ({len(audio) / k.sample_rate:.1f}s)")
        made.append(path)
    # Free the GPU for Chatterbox: sharing it is what made the first bake-off crawl.
    pipes.clear()
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return made


def main() -> int:
    ap = argparse.ArgumentParser(description="Audition cloned voices for Stella")
    ap.add_argument("--voices", nargs="*", help="Kokoro voices to use as seeds (default: all female English voices)")
    ap.add_argument("--clip", action="append", help="your own WAV to audition (repeatable)")
    ap.add_argument("--no-play", action="store_true", help="just make and save the WAVs")
    ap.add_argument("--seeds-only", action="store_true", help="make the Kokoro seed clips and stop")
    a = ap.parse_args()

    cfg = load_config()
    seeds: list[tuple[str, Path | None]] = [("built-in", None)]
    if a.clip:
        seeds += [(Path(c).stem, Path(c) if Path(c).is_absolute() else ROOT / c) for c in a.clip]
    if not a.clip or a.voices:
        names = a.voices or KOKORO_VOICES
        print("Making seed clips with Kokoro...")
        made = make_seeds(names, ROOT / "voices" / "seeds", float(cfg["tts"].get("kokoro", {}).get("speed", 1.0)))
        seeds += [(p.stem, p) for p in made]
    if a.seeds_only:
        return 0
    for name, path in seeds:
        if path is not None and not path.exists():
            print(f"  missing clip: {path}")
            return 1

    print("\nStarting Chatterbox...")
    voice = ChatterboxVoice(cfg["tts"].get("chatterbox", {}) or {})
    if not a.no_play:
        import sounddevice as sd
    out = data_folder() / "voice_test" / "audition"
    out.mkdir(parents=True, exist_ok=True)
    gap = np.zeros(int(voice.sample_rate * 0.5), dtype=np.float32)
    try:
        for i, (name, path) in enumerate(seeds, 1):
            t0 = time.perf_counter()
            parts = []
            for line in LINES:
                line = voice_tags(line, voice.tags)
                audio = voice.synth(line) if path is None else voice.say_as(line, str(path))
                if audio is not None:
                    parts += [audio, gap]
            if not parts:
                print(f"  [{i}/{len(seeds)}] {name}: no audio")
                continue
            clip = np.concatenate(parts)
            (out / f"{name}.wav").write_bytes(encode_wav(clip, voice.sample_rate))
            print(f"\n  [{i}/{len(seeds)}] {name}   ({time.perf_counter() - t0:.1f}s to make)")
            if not a.no_play:
                sd.play(clip, voice.sample_rate)
                sd.wait()
                time.sleep(0.6)
    finally:
        voice.close()
    print(f"\nSaved to {out}. Replay any of them by double-clicking.")
    print("Like one? Set tts.chatterbox.voice_clip to voices/seeds/<name>.wav in config.local.yaml.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
