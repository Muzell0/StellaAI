"""Make Stella's own voice.

    python scripts/make_voice.py record                    # read a few lines into the mic -> voices/stella.wav
    python scripts/make_voice.py prep designed.mp3         # tidy a clip you downloaded or recorded elsewhere
    python scripts/make_voice.py check voices/stella.wav   # is this clip good to clone?
    python scripts/make_voice.py blend bf_emma:0.6 af_heart:0.4   # mix Kokoro voices -> voices/stella.pt

Then point her at it in config.local.yaml:

    tts:
      custom_voice:
        clip: voices/stella.wav        # Chatterbox clones this
        kokoro_voice: voices/stella.pt # Kokoro uses this

Three ways to get a voice that's hers (docs/VOICES.md, "Her own voice", has the details):
  1. Design one on ElevenLabs (describe the voice), download a sample, `prep` it, Chatterbox clones it locally.
  2. Record someone who said yes (or yourself), with `record`.
  3. Blend Kokoro voices with `blend`: free, local, instant, no cloning at all.

Only use a voice you have the right to use. Everything this makes goes in voices/ (WAVs and .pt files
are gitignored, so they never get pushed).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from stella import voiceclip  # noqa: E402

# Lines to read when recording. Mixed moods, because the clone copies the delivery, not just the sound.
READ_THIS = [
    "Oh, you're back. I was starting to think you'd finally gone outside.",
    "Okay, your timer's set. Ten minutes, and I'm not reminding you twice.",
    "Wait, seriously? Another SSD? You have three. ...Fine, I'll look it up.",
    "Hey. That sounds rough. Do you want to talk about it, or should I just keep you company?",
]

RECORD_RATE = 48000


def report(path: Path) -> int:
    info, problems = voiceclip.describe(path)
    print(f"  {path}: {info}")
    if not problems:
        print("  Looks good to clone.")
        return 0
    for p in problems:
        print(f"  - {p}")
    return 1


def config_hint(path: Path, key: str) -> None:
    try:
        shown = path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        shown = str(path)
    print(f"\nTo use it, put this in config.local.yaml:\n\n  tts:\n    custom_voice:\n      {key}: {shown}\n")


def cmd_check(a) -> int:
    return report(Path(a.file))


def cmd_prep(a) -> int:
    src = Path(a.file)
    audio, sr = voiceclip.load_clip(src)
    out = Path(a.out) if a.out else ROOT / "voices" / "stella.wav"
    if out.resolve() == src.resolve():
        print("Pick a different --out: prep never overwrites the original.")
        return 2
    clean = voiceclip.prepare_clip(audio, sr, max_seconds=a.max_seconds)
    voiceclip.save_clip(clean, out)
    print(f"Saved {out} ({len(clean) / voiceclip.CLIP_RATE:.1f} s, mono {voiceclip.CLIP_RATE} Hz).")
    code = report(out)
    config_hint(out, "clip")
    return code


def record_audio(seconds: float, device=None, sd=None) -> np.ndarray:
    """Record from the mic (sounddevice), with a countdown."""
    if sd is None:
        import sounddevice as sd
    for n in (3, 2, 1):
        print(f"  {n}...", flush=True)
        time.sleep(1)
    print(f"  Recording for {seconds:g} seconds. Go!\n", flush=True)
    audio = sd.rec(int(seconds * RECORD_RATE), samplerate=RECORD_RATE, channels=1, dtype="float32", device=device)
    sd.wait()
    print("  Done.\n")
    return np.asarray(audio, dtype=np.float32).reshape(-1)


def cmd_record(a) -> int:
    out = Path(a.out) if a.out else ROOT / "voices" / "stella.wav"
    if out.exists() and not a.force:
        print(f"{out} already exists. Use --out for a new name, or --force to replace it.")
        return 2
    print("Read these out loud, in the voice you want her to have (sass included).")
    print("Quiet room, mic about a hand's width away, no music.\n")
    for line in READ_THIS:
        print(f"    {line}")
    print()
    if not a.yes:
        input("Press Enter when you're ready...")
    raw = record_audio(a.seconds, device=a.device)
    problems = voiceclip.check_clip(raw, RECORD_RATE)
    raw_path = out.with_name(out.stem + ".raw.wav")
    voiceclip.save_clip(raw, raw_path, RECORD_RATE)     # keep the untouched take too
    clean = voiceclip.prepare_clip(raw, RECORD_RATE)
    voiceclip.save_clip(clean, out)
    print(f"Saved {out} (and the untouched take as {raw_path.name}).")
    if any("silent" in p or "quiet" in p for p in problems):
        print("  The mic barely heard you. Check audio.input_device (numbers from scripts/check_setup.py).")
    code = report(out)
    config_hint(out, "clip")
    print("Hear it: set tts.engine: chatterbox, then python scripts/voice_test.py chatterbox")
    return code


def parse_mix(items: list[str]) -> list[tuple[str, float]]:
    """["bf_emma:0.6", "af_heart"] -> [("bf_emma", 0.6), ("af_heart", 1.0)], weights scaled to add up to 1."""
    mix = []
    for item in items:
        name, _, weight = item.partition(":")
        name = name.strip()
        if not name:
            raise ValueError(f"no voice name in '{item}'")
        try:
            w = float(weight) if weight else 1.0
        except ValueError:
            raise ValueError(f"'{weight}' isn't a number (use name:0.5)") from None
        if w <= 0:
            raise ValueError(f"weights must be above 0 ('{item}')")
        mix.append((name, w))
    if not mix:
        raise ValueError("name at least one voice, like bf_emma:0.6 af_heart:0.4")
    total = sum(w for _, w in mix)
    return [(n, w / total) for n, w in mix]


def blend(mix: list[tuple[str, float]], out: Path, lang: str = "b", pipeline=None):
    """Mix Kokoro voices (their style vectors) and save the result as a .pt file Kokoro can load."""
    import torch

    if pipeline is None:
        from kokoro import KPipeline
        pipeline = KPipeline(lang_code=lang, repo_id="hexgrad/Kokoro-82M", model=False)
    packs = [pipeline.load_voice(name) for name, _ in mix]
    voice = sum(w * pack for (_, w), pack in zip(mix, packs))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(voice, str(out))
    return voice


def cmd_blend(a) -> int:
    try:
        mix = parse_mix(a.voices)
    except ValueError as e:
        print(e)
        return 2
    out = Path(a.out) if a.out else ROOT / "voices" / "stella.pt"
    if out.suffix.lower() != ".pt":
        print("The output has to end in .pt")
        return 2
    blend(mix, out, lang=a.lang)
    print(f"Saved {out}: " + " + ".join(f"{w:.0%} {n}" for n, w in mix))
    config_hint(out, "kokoro_voice")
    print(f"Keep tts.kokoro.lang_code: {a.lang} (b = British, a = American), and hear it with:"
          "\n  python scripts/voice_test.py kokoro")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Make Stella's own voice")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("record", help="read a few lines into the mic")
    r.add_argument("--out", help="where to save it (default voices/stella.wav)")
    r.add_argument("--seconds", type=float, default=15)
    r.add_argument("--device", type=int, default=None, help="mic number (from scripts/check_setup.py)")
    r.add_argument("--force", action="store_true", help="replace the file if it exists")
    r.add_argument("--yes", action="store_true", help="don't wait for Enter")
    r.set_defaults(func=cmd_record)

    p = sub.add_parser("prep", help="tidy a clip: trim, even out the volume, mono 24 kHz WAV")
    p.add_argument("file")
    p.add_argument("--out", help="where to save it (default voices/stella.wav)")
    p.add_argument("--max-seconds", type=float, default=voiceclip.BEST_SECONDS[1])
    p.set_defaults(func=cmd_prep)

    c = sub.add_parser("check", help="is this clip good to clone?")
    c.add_argument("file")
    c.set_defaults(func=cmd_check)

    b = sub.add_parser("blend", help="mix Kokoro voices into her own (name:weight ...)")
    b.add_argument("voices", nargs="+", help="like bf_emma:0.6 af_heart:0.4")
    b.add_argument("--out", help="where to save it (default voices/stella.pt)")
    b.add_argument("--lang", default="b", help="b = British, a = American (match tts.kokoro.lang_code)")
    b.set_defaults(func=cmd_blend)

    a = ap.parse_args(argv)
    try:
        return a.func(a)
    except (OSError, ValueError) as e:
        print(f"Couldn't do that: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
