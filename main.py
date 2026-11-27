"""Stella - Phase 1: the talking loop.

    python main.py            voice mode (press Enter and talk, or just type a message)
    python main.py --text     text mode (type instead of talk, great for testing)
    python main.py --quiet    no voice output, text replies only
"""

from __future__ import annotations

import argparse
import sys
import time

import stella.quiet  # noqa: F401  (must come first: silences harmless library warnings)

from dotenv import load_dotenv

from stella.brain import Brain, format_stats
from stella.config import load_config
from stella.speak import Speaker
from stella.text import SentenceChunker

EXIT_WORDS = ("goodbye", "bye", "shut down", "shutdown", "power down", "exit", "quit")


def is_exit(text: str, name: str = "") -> bool:
    """True for 'goodbye', 'goodbye Stella', 'Stella, shut down', etc. Follows the configured name."""
    t = text.lower().strip(" .!?,")
    if t in EXIT_WORDS:
        return True
    n = name.lower()
    if not n:
        return False
    for w in EXIT_WORDS:
        if t in (f"{w} {n}", f"{w}, {n}", f"{n} {w}", f"{n}, {w}"):
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Stella local voice assistant")
    parser.add_argument("--text", action="store_true", help="type instead of using the mic")
    parser.add_argument("--quiet", action="store_true", help="don't speak replies out loud")
    parser.add_argument("--config", default=None, help="path to a config file")
    args = parser.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    if args.quiet:
        cfg["tts"]["engine"] = "none"

    name = cfg["assistant"].get("name", "Stella")
    show_timings = bool(cfg["debug"].get("show_timings", False))

    print(f"\n  ==== {name} :: booting ====\n")

    print("[boot] loading voice...")
    speaker = Speaker(cfg["tts"], cfg["audio"])

    print(f"[boot] connecting brain -> {cfg['llm'].get('model')} @ {cfg['llm'].get('base_url')}")
    brain = Brain(cfg["llm"], cfg["assistant"])
    print("[boot] warming up brain (loads the model into VRAM)...")
    t0 = time.perf_counter()
    try:
        brain.warmup()
        print(f"[boot] brain ready in {time.perf_counter() - t0:.1f}s")
    except Exception as e:
        print(f"[boot] brain warmup failed: {e}")
        print("[boot] Is Ollama (or KoboldCpp) running? Check llm.base_url and llm.model in config.yaml.")

    mic = stt = None
    if not args.text:
        from stella.audio import Microphone
        from stella.stt import Transcriber

        print(f"[boot] loading Whisper '{cfg['stt'].get('model')}'...")
        stt = Transcriber(cfg["stt"])
        print(f"[boot] Whisper running on {stt.device} ({stt.compute_type})")

        mic = Microphone(cfg["audio"])
        if mic.threshold is None:
            print("[boot] calibrating mic, stay quiet for a sec...")
            mic.calibrate()
        print(f"[boot] mic threshold: {mic.threshold:.4f}")

    print(f"\n  ==== {name} online ====")
    print("  Say/type 'goodbye' to shut down. Ctrl+C to force quit.\n")
    speaker.say(f"{name} online.")
    speaker.wait()

    while True:
        # ---------- 1. Get what you said ----------
        try:
            if args.text:
                user_text = input("You: ").strip()
                t_heard = time.perf_counter()
            else:
                typed = input("[Enter] to talk, or type a message: ").strip()
                if typed:
                    # Typed instead of talking: skip the mic and Whisper entirely.
                    user_text = typed
                    t_heard = time.perf_counter()
                else:
                    print("  listening...")
                    audio = mic.record_utterance()
                    if audio is None:
                        print("  (didn't catch anything)\n")
                        continue
                    t_end_speech = time.perf_counter()
                    user_text = stt.transcribe(audio)
                    t_heard = time.perf_counter()
                    if not user_text:
                        print("  (couldn't make that out)\n")
                        continue
                    print(f"You: {user_text}")
                    if show_timings:
                        print(f"  [stt {t_heard - t_end_speech:.2f}s]")
        except (KeyboardInterrupt, EOFError):
            print()
            break

        if not user_text:
            continue

        # ---------- 2. Shut down? ----------
        if is_exit(user_text, name):
            print(f"{name}: Shutting down. Later.")
            speaker.say("Shutting down. Later.")
            speaker.wait()
            break

        # ---------- 3. Think + talk at the same time ----------
        timings: dict[str, float] = {}
        speaker.on_first_audio = lambda: timings.setdefault("audio", time.perf_counter())
        chunker = SentenceChunker(fast_start=bool(cfg["tts"].get("fast_start", True)))
        print(f"{name}: ", end="", flush=True)
        try:
            for token in brain.stream_reply(user_text):
                timings.setdefault("token", time.perf_counter())
                print(token, end="", flush=True)
                for sentence in chunker.feed(token):
                    speaker.say(sentence)
            for sentence in chunker.flush():
                speaker.say(sentence)
            print()
        except KeyboardInterrupt:
            print("\n  (interrupted)")
            continue
        except Exception as e:
            print(f"\n[brain] couldn't reach the LLM: {e}")
            print("[brain] Is Ollama (or KoboldCpp) running? Check llm.base_url and llm.model in config.yaml.\n")
            continue

        speaker.wait()

        if show_timings and "token" in timings:
            line = f"  [first word {timings['token'] - t_heard:.2f}s"
            if "audio" in timings:
                line += f" | first audio {timings['audio'] - t_heard:.2f}s"
            print(line + "]")
            stats = format_stats(brain.last_stats)
            if stats:
                print(f"  [{stats}]")
        print()

    print(f"  ==== {name} offline ====")
    return 0


if __name__ == "__main__":
    sys.exit(main())
