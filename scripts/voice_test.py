"""Voice bake-off: hear the same Stella lines in different voices, and see how fast each one is.

    python scripts/voice_test.py                         # whatever tts.engine is set to
    python scripts/voice_test.py kokoro chatterbox       # compare engines back to back
    python scripts/voice_test.py chatterbox --no-play    # just time it and save the WAVs

Each engine uses its settings from config.yaml / config.local.yaml. WAVs are saved to
her data folder (voice_test/<engine>/) so you can replay them or send them to someone.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stella.paths import current as data_folder  # noqa: E402  (her data folder: %APPDATA%\Stella on Windows)

import stella.quiet  # noqa: E402,F401
from dotenv import load_dotenv  # noqa: E402

from stella.config import load_config  # noqa: E402
from stella.speak import apply_pronunciations  # noqa: E402
from stella.text import clean_for_speech, speakable, voice_tags  # noqa: E402
from stella.voices import ENGINES, _build, apply_custom_voice, encode_wav  # noqa: E402

LINES = [
    "Stella online.",
    "It's 11:31 PM. You're gonna be up all night, aren't you?",
    "Oh, leg day, huh? That's way better. Still, I'll be watching you.",
    "Wait, seriously? You want to buy another SSD? You have three.",
    "Hey. That sounds rough. Do you want to talk about it, or should I just keep you company?",
    "Your GPU is sitting at 41°C and basically asleep. Go play something.",
    "You're the best? I know. [chuckle] But thanks.",
    "It's late, {user}. Get some sleep, goodnight.",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare Stella's voices")
    ap.add_argument("engines", nargs="*", help=f"any of: {', '.join(e for e in ENGINES if e != 'none')}")
    ap.add_argument("--no-play", action="store_true", help="don't play out loud, just time and save")
    ap.add_argument("--line", action="append", help="use your own line (repeatable)")
    a = ap.parse_args()

    load_dotenv(ROOT / ".env")
    cfg = load_config()
    engines = a.engines or [cfg["tts"].get("engine", "kokoro")]
    user = cfg["assistant"].get("user_name", "")
    lines = [line.format(user=user or "boss") for line in (a.line or LINES)]
    pronounce = cfg["tts"].get("pronounce") or {}

    if not a.no_play:
        import sounddevice as sd

    summary = []
    for engine in engines:
        print(f"\n=== {engine} ===")
        tts = copy.deepcopy(cfg["tts"])
        tts["engine"] = engine
        tts = apply_custom_voice(tts)       # her own voice, if tts.custom_voice is set
        t0 = time.perf_counter()
        try:
            voice = _build(engine, tts)
        except Exception as e:
            print(f"  couldn't start: {e}")
            summary.append((engine, None, None, None))
            continue
        if voice is None or getattr(voice, "direct", False):
            print("  (this engine plays directly; nothing to time)")
            continue
        load = time.perf_counter() - t0
        print(f"  loaded in {load:.1f}s ({voice.sample_rate} Hz)")
        out_dir = data_folder() / "voice_test" / engine
        out_dir.mkdir(parents=True, exist_ok=True)
        times, rtfs = [], []
        for i, line in enumerate(lines, 1):
            # Same prep Stella's Speaker does: sound tags, markdown, numbers, pronunciations.
            text = clean_for_speech(voice_tags(line, getattr(voice, "tags", ())))
            if not getattr(voice, "phonemes", False):
                text = speakable(text)
            text = apply_pronunciations(text, pronounce, kokoro=getattr(voice, "phonemes", False))
            t1 = time.perf_counter()
            audio = voice.synth(text)
            dt = time.perf_counter() - t1
            if audio is None or not len(audio):
                print(f"  [{i}] no audio")
                continue
            secs = len(audio) / voice.sample_rate
            times.append(dt)
            rtfs.append(dt / secs)
            (out_dir / f"{i:02d}.wav").write_bytes(encode_wav(audio, voice.sample_rate))
            print(f"  [{i}] {dt:.2f}s to make {secs:.1f}s of audio: {line}")
            if not a.no_play:
                sd.play(audio, voice.sample_rate)
                sd.wait()
                time.sleep(0.35)
        if hasattr(voice, "close"):
            voice.close()
        if times:
            summary.append((engine, load, sum(times) / len(times), sum(rtfs) / len(rtfs)))
        print(f"  saved to {out_dir}")

    print("\n engine        load     avg per line   speed")
    for engine, load, avg, rtf in summary:
        if load is None:
            print(f" {engine:12}  failed to start")
        else:
            fast = "faster than real time" if rtf < 1 else "SLOWER than real time"
            print(f" {engine:12}  {load:5.1f}s   {avg:5.2f}s         {1 / rtf:4.1f}x ({fast})")
    print("\n(Lower 'avg per line' = she starts talking sooner. Anything well under a second feels snappy.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
