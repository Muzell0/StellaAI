"""Stella: a local, voice-driven AI assistant.

    python main.py            hands-free: say "Hey Stella" (or "Stella, ...") and talk. You can also type.
    python main.py --ptt      push-to-talk: press Enter, then talk (the Phase 1 way)
    python main.py --text     text only: type to her (great for testing)
    python main.py --quiet    no voice output, text replies only

    python main.py --wake name   force the Whisper name check ("Stella, what time is it?")
    python main.py --wake oww    force the trained wake word model (models/hey_stella.onnx)
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time

import stella.quiet  # noqa: F401  (must come first: silences harmless library warnings)

from dotenv import load_dotenv

from stella.brain import Brain, format_stats
from stella.config import ROOT, load_config
from stella.speak import Speaker
from stella.text import SentenceChunker
from stella.tools import ToolBox

EXIT_WORDS = ("goodbye", "bye", "shut down", "shutdown", "power down", "exit", "quit")

try:  # make colors work in older Windows consoles too
    import colorama
    colorama.just_fix_windows_console()
except Exception:
    pass
DIM, CYAN, RESET = "\033[2m", "\033[36m", "\033[0m"


def status(msg: str) -> None:
    print(f"{DIM}  {msg}{RESET}", flush=True)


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


class Stella:
    """Everything that turns your words into her spoken reply. Shared by every mode."""

    def __init__(self, cfg: dict, brain: Brain, speaker: Speaker) -> None:
        self.cfg = cfg
        self.brain = brain
        self.speaker = speaker
        self.name = cfg["assistant"].get("name", "Stella")
        self.show_timings = bool(cfg["debug"].get("show_timings", False))

    def announce(self, text: str) -> None:
        """Stella speaks up on her own (a timer finished, etc)."""
        print(f"\n{CYAN}{self.name}:{RESET} {text}")
        self.speaker.chime("wake")
        self.speaker.say(text)

    def shutdown_line(self) -> None:
        print(f"{self.name}: Shutting down. Later.")
        self.speaker.say("Shutting down. Later.")
        self.speaker.wait()

    def respond(self, user_text: str, t_heard: float) -> None:
        timings: dict[str, float] = {}
        self.speaker.on_first_audio = lambda: timings.setdefault("audio", time.perf_counter())
        chunker = SentenceChunker(fast_start=bool(self.cfg["tts"].get("fast_start", True)))
        print(f"{CYAN}{self.name}:{RESET} ", end="", flush=True)
        try:
            for token in self.brain.stream_reply(user_text):
                timings.setdefault("token", time.perf_counter())
                print(token, end="", flush=True)
                for sentence in chunker.feed(token):
                    self.speaker.say(sentence)
            for sentence in chunker.flush():
                self.speaker.say(sentence)
            print()
        except Exception as e:
            print(f"\n[brain] couldn't reach the LLM: {e}")
            print("[brain] Is Ollama (or KoboldCpp) running? Check llm.base_url and llm.model in config.yaml.\n")
            return

        self.speaker.wait()

        for tool_name, tool_args, result in getattr(self.brain, "last_tool_calls", []):
            args = ", ".join(f"{k}={v}" for k, v in (tool_args or {}).items())
            status(f"[tool {tool_name}({args}) -> {result.splitlines()[0][:90]}]")

        if self.show_timings and "token" in timings:
            line = f"[first word {timings['token'] - t_heard:.2f}s"
            if "audio" in timings:
                line += f" | first audio {timings['audio'] - t_heard:.2f}s"
            status(line + "]")
            stats = format_stats(self.brain.last_stats)
            if stats:
                status(f"[{stats}]")
        print()


# ---------------------------------------------------------------------- modes

def run_text(st: Stella) -> None:
    while True:
        try:
            user_text = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return
        if not user_text:
            continue
        if is_exit(user_text, st.name):
            st.shutdown_line()
            return
        st.respond(user_text, time.perf_counter())


def run_push_to_talk(st: Stella, stt) -> None:
    from stella.audio import Microphone

    mic = Microphone(st.cfg["audio"])
    if mic.threshold is None:
        print("[boot] calibrating mic, stay quiet for a sec...")
        mic.calibrate()
    print(f"[boot] mic threshold: {mic.threshold:.4f}\n")

    while True:
        try:
            typed = input("[Enter] to talk, or type a message: ").strip()
            if typed:
                user_text, t_heard = typed, time.perf_counter()
            else:
                print("  listening...")
                audio = mic.record_utterance()
                if audio is None:
                    status("(didn't catch anything)\n")
                    continue
                t_end = time.perf_counter()
                user_text = stt.transcribe(audio)
                t_heard = time.perf_counter()
                if not user_text:
                    status("(couldn't make that out)\n")
                    continue
                print(f"You: {user_text}")
                if st.show_timings:
                    status(f"[stt {t_heard - t_end:.2f}s]")
        except (KeyboardInterrupt, EOFError):
            print()
            return
        if is_exit(user_text, st.name):
            st.shutdown_line()
            return
        st.respond(user_text, t_heard)


def setup_wake(cfg: dict, forced: str | None):
    """Returns (mode, detector). mode is 'oww' or 'name'."""
    from stella.wake import OWWDetector

    wcfg = cfg.get("wake", {}) or {}
    mode = forced or wcfg.get("mode", "auto")
    model = str(wcfg.get("model", "models/hey_stella.onnx"))
    is_file = model.endswith((".onnx", ".tflite"))
    if is_file and not model.replace("\\", "/").startswith("/") and ":" not in model:
        model = str(ROOT / model)
    exists = (not is_file) or os.path.exists(model)

    if mode == "auto":
        mode = "oww" if exists else "name"
    if mode == "oww":
        if not exists:
            print(f"[wake] no wake word model at {model}; using the name check instead.")
            print("[wake] Train one with docs/WAKE_WORD.md, then drop it in models/.")
            return "name", None
        try:
            det = OWWDetector(model, threshold=float(wcfg.get("threshold", 0.5)))
            return "oww", det
        except Exception as e:
            print(f"[wake] couldn't load the wake word model ({e}); using the name check instead.")
            return "name", None
    return "name", None


def run_hands_free(st: Stella, stt, forced_wake: str | None) -> None:
    from stella.listener import Listener
    from stella.vad import load_vad
    from stella.wake import NameMatcher

    cfg = st.cfg
    wcfg = cfg.get("wake", {}) or {}
    follow_up = float(wcfg.get("follow_up_seconds", 6))
    sounds = bool(wcfg.get("sounds", True))
    show_ignored = bool(wcfg.get("show_ignored", False))

    mode, detector = setup_wake(cfg, forced_wake)
    matcher = NameMatcher(wcfg.get("names") or [st.name])
    print("[boot] loading voice detector...")
    vad = load_vad()

    events: queue.Queue = queue.Queue()
    listener = Listener(
        events, vad, detector,
        wake_threshold=float(wcfg.get("threshold", 0.5)),
        near_threshold=float(wcfg["show_near_misses"]) if wcfg.get("show_near_misses") else None,
        vad_threshold=float((cfg.get("vad", {}) or {}).get("threshold", 0.5)),
        silence_seconds=float(cfg["audio"].get("silence_seconds", 0.6)),
        device=cfg["audio"].get("input_device"),
    )
    listener.start()
    toolbox = getattr(st.brain, "tools", None)
    if toolbox is not None:  # timers etc. speak up between turns, never over a reply
        toolbox.set_announcer(lambda text: events.put(("announce", text)))

    def read_stdin():
        for line in sys.stdin:
            events.put(("typed", line.strip()))
        events.put(("eof", None))

    threading.Thread(target=read_stdin, daemon=True).start()

    if mode == "oww":
        how = f"say \"Hey {st.name}\" (wake word model: {detector.name})"
    else:
        how = f"say \"{st.name}, ...\" or \"Hey {st.name}, ...\" in one breath"
    print(f"\n  Hands-free: {how}. Or just type and press Enter.\n")

    def chime(kind: str) -> None:
        if sounds:
            st.speaker.chime(kind)

    def go_idle() -> None:
        listener.idle()
        status(f"(waiting for \"{st.name}\")")

    def handle(text: str, t_heard: float) -> bool:
        """Returns False when it's time to shut down."""
        listener.pause()
        if is_exit(text, st.name):
            st.shutdown_line()
            return False
        st.respond(text, t_heard)
        listener.capture(timeout=follow_up)   # conversation mode: keep listening for a follow-up
        status(f"(listening for a follow-up for {follow_up:g}s...)")
        return True

    go_idle()
    try:
        while True:
            try:
                kind, payload = events.get(timeout=0.25)  # timeout keeps Ctrl+C working on Windows
            except queue.Empty:
                continue

            if kind == "eof":
                return
            if kind == "typed":
                if payload and not handle(payload, time.perf_counter()):
                    return
                continue

            if kind == "announce":
                listener.pause()
                st.announce(payload)
                st.speaker.wait()
                go_idle()
                continue

            if kind == "wake":
                chime("wake")
                status(f"(wake word {payload:.2f}) listening...")
                continue

            if kind == "near":
                status(f"(almost woke: {payload:.2f}, threshold is {listener.wake_threshold:.2f})")
                continue

            if kind == "timeout":
                chime("sleep")
                go_idle()
                continue

            # "segment" (name mode: maybe for her) or "command" (definitely for her)
            t_end = time.perf_counter()
            text = stt.transcribe(payload)
            t_heard = time.perf_counter()

            if kind == "segment":
                rest = matcher.match(text) if text else None
                if rest is None:
                    if show_ignored and text:
                        status(f"(not for me: \"{text}\")")
                    listener.idle()
                    continue
                if rest == "":
                    chime("wake")
                    print(f"You: {text}")
                    listener.capture(timeout=5.0)
                    status("listening...")
                    continue
                text = rest
            else:
                if not text:
                    status("(couldn't make that out)")
                    chime("sleep")
                    go_idle()
                    continue
                rest = matcher.match(text)
                if rest == "":  # just "Stella?" during a follow-up: she's listening, not a question
                    chime("wake")
                    print(f"You: {text}")
                    listener.capture(timeout=5.0)
                    status("listening...")
                    continue
                if rest:  # "Hey Stella, ..." again during a follow-up: drop the name
                    text = rest

            print(f"You: {text}")
            if st.show_timings:
                status(f"[stt {t_heard - t_end:.2f}s]")
            if not handle(text, t_heard):
                return
    except KeyboardInterrupt:
        print()
    finally:
        listener.stop()


# ---------------------------------------------------------------------- boot

def main() -> int:
    parser = argparse.ArgumentParser(description="Stella local voice assistant")
    parser.add_argument("--text", action="store_true", help="type instead of using the mic")
    parser.add_argument("--ptt", action="store_true", help="push-to-talk: press Enter, then talk")
    parser.add_argument("--wake", choices=["auto", "oww", "name"], default=None, help="how she knows you're talking to her")
    parser.add_argument("--quiet", action="store_true", help="don't speak replies out loud")
    parser.add_argument("--config", default=None, help="path to a config file")
    args = parser.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    cfg.setdefault("wake", {})
    if args.quiet:
        cfg["tts"]["engine"] = "none"

    name = cfg["assistant"].get("name", "Stella")
    print(f"\n  ==== {name} :: booting ====\n")

    print("[boot] loading voice...")
    speaker = Speaker(cfg["tts"], cfg["audio"])

    toolbox = ToolBox(cfg.get("tools", {}))
    if toolbox.tools:
        print(f"[boot] tools: {', '.join(toolbox.tools)}")
    print(f"[boot] connecting brain -> {cfg['llm'].get('model')} @ {cfg['llm'].get('base_url')}")
    brain = Brain(cfg["llm"], cfg["assistant"], tools=toolbox)
    print("[boot] warming up brain (loads the model into VRAM)...")
    t0 = time.perf_counter()
    try:
        brain.warmup()
        print(f"[boot] brain ready in {time.perf_counter() - t0:.1f}s")
    except Exception as e:
        print(f"[boot] brain warmup failed: {e}")
        print("[boot] Is Ollama (or KoboldCpp) running? Check llm.base_url and llm.model in config.yaml.")

    st = Stella(cfg, brain, speaker)
    toolbox.set_announcer(st.announce)  # text / push-to-talk: speak right away

    stt = None
    if not args.text:
        from stella.stt import Transcriber

        print(f"[boot] loading Whisper '{cfg['stt'].get('model')}'...")
        stt = Transcriber(cfg["stt"])
        print(f"[boot] Whisper running on {stt.device} ({stt.compute_type})")

    hands_free = not args.text and not args.ptt and cfg["wake"].get("mode", "auto") != "off"

    print(f"\n  ==== {name} online ====")
    print("  Say or type 'goodbye' to shut down. Ctrl+C to force quit.")
    speaker.say(f"{name} online.")
    speaker.wait()

    if args.text:
        print()
        run_text(st)
    elif hands_free:
        run_hands_free(st, stt, args.wake)
    else:
        print()
        run_push_to_talk(st, stt)

    print(f"  ==== {name} offline ====")
    return 0


if __name__ == "__main__":
    sys.exit(main())
