"""Stella: a local, voice-driven AI assistant.

    python main.py            hands-free: say "Hey Stella" (or "Stella, ...") and talk. You can also type.
    python main.py --ptt      push-to-talk: press Enter, then talk (the Phase 1 way)
    python main.py --text     text only: type to her (great for testing)
    python main.py --quiet    no voice output, text replies only

    python main.py --wake name   force the Whisper name check ("Stella, what time is it?")
    python main.py --wake oww    force the trained wake word model (models/hey_stella.onnx)
    python main.py --no-web      don't start her web page (http://127.0.0.1:8765)
"""

from __future__ import annotations

import argparse
import os
import queue
import random
import re
import sys
import threading
import time
from pathlib import Path

import stella.quiet  # noqa: F401  (must come first: silences harmless library warnings)

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    venv = Path(__file__).resolve().parent / ".venv" / "Scripts" / "activate"
    sys.exit(
        "Stella's packages aren't loaded: this looks like your system Python, not her venv.\n"
        "Activate it first (your prompt will start with (.venv)), then try again:\n\n"
        "    .venv\\Scripts\\activate\n"
        "    python main.py\n"
        + ("" if venv.exists() else "\n(No .venv folder found here. See the README's setup steps.)\n")
    )

from stella.brain import Brain, format_stats
from stella.config import ROOT, ConfigError, load_config
from stella.knowledge import FolderWatcher, KnowledgeBase, watch_settings
from stella.memory import ConversationLog, FactStore, Memory, VaultWriter
from stella.remote import RemoteError, RemoteServer, remote_settings
from stella.sounds import ThinkingCue
from stella.speak import Speaker
from stella.text import SentenceChunker
from stella.voices import planned_tags
from stella.style import (_words, drop_repeats, is_assistant_ism, is_copy, is_repeat, least_repeated,
                          opening_words, pick_greeting, scrub)
from stella.tools import ToolBox
from stella.web import NullBus

# Cutting in just to make her stop: she goes quiet and listens, she doesn't answer "stop".
STOP_PHRASES = {"stop", "stop it", "stop talking", "shut up", "shh", "shush", "hush", "quiet", "be quiet",
                "never mind", "nevermind", "ok", "okay", "okay okay", "ok ok", "got it", "alright", "all right",
                "enough", "that's enough", "thanks", "thank you", "cool", "wait", "hold on", "hang on"}


def is_stop(text: str, name: str = "Stella") -> bool:
    t = re.sub(r"[^a-z' ]", " ", (text or "").lower()).replace(name.lower(), " ")
    t = re.sub(r"\b(hey|yo|please)\b", " ", t)
    return " ".join(t.split()) in STOP_PHRASES


def is_own_echo(text: str, heard: str, unspoken: list[str]) -> bool:
    """Was what 'he said' after cutting her off really just her own voice coming back through the
    speakers? True if it's empty, or nearly every word of it is something she was saying."""
    words = _words(text)
    if not words:
        return True
    her = _words(heard.replace("...", " ") + " " + " ".join(unspoken))
    hers = set(her)
    if len(words) == 1:
        return words[0] in hers and not is_stop(text)
    # Echo repeats her words in her order. Sharing vocabulary isn't enough ("tell me more about EMT
    # classes" reuses her words but is obviously him), so it also needs a run of her words in a row.
    k = min(3, len(words))
    runs = {tuple(her[i:i + k]) for i in range(len(her) - k + 1)}
    in_a_row = any(tuple(words[i:i + k]) in runs for i in range(len(words) - k + 1))
    return in_a_row and sum(w in hers for w in words) / len(words) >= 0.7


REMOTE_LISTEN_SECONDS = 10.0   # after a remote press: how long she waits for you to start talking

EXIT_WORDS = ("goodbye", "bye", "shut down", "shutdown", "power down", "exit", "quit")

# How she signs off. {user} is your name. Each sentence is spoken separately so she pauses between them.
SIGN_OFFS = (
    "Shutting down. Try not to miss me.",
    "Alright, I'm out. Behave.",
    "Going offline. You know where to find me.",
    "Fine. I'll be here when you need me. Obviously.",
    "Logging off. Don't break anything while I'm gone.",
)
LATE_SIGN_OFFS = (   # 11 PM to 5 AM
    "Shutting down. Go to bed, {user}.",
    "Night, {user}. Actually sleep this time.",
    "It's late, {user}. Get some sleep, goodnight.",
)


def voice_prompt(tags) -> str:
    """The line that tells her which real sounds her voice can make (Chatterbox Turbo: [chuckle]...)."""
    if not tags:
        return ""
    sounds = ", ".join(f"[{t}]" for t in sorted(tags))
    return (f"Your voice can make a few real sounds: write {sounds} inline where a person would actually make "
            "that sound. Use them rarely (most replies have none, never more than one), and never when things "
            "are serious.")


def pick_sign_off(user: str, hour: int, rng=random) -> str:
    late = hour >= 23 or hour < 5
    line = rng.choice(LATE_SIGN_OFFS if late and user else SIGN_OFFS)
    return line.format(user=user)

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

    def __init__(self, cfg: dict, brain: Brain, speaker: Speaker, bus=None, log=None) -> None:
        self.cfg = cfg
        self.log = log                # ConversationLog (None = don't keep a log)
        self.brain = brain
        self.speaker = speaker
        self.bus = bus or NullBus()   # the web page listens here (NullBus = page is off)
        self.mic = None               # the hands-free Listener, once it exists (for mic levels)
        self.name = cfg["assistant"].get("name", "Stella")
        self.show_timings = bool(cfg["debug"].get("show_timings", False))
        # Barge-in: he can cut her off. interrupt() is called from the mic thread.
        self._cut = threading.Event()
        self._responding = False
        self._turn_user = ""
        self.cut_info: dict | None = None    # set when he cut her off, until the main loop deals with it
        # Little sounds. The voice modes (hands-free, push-to-talk) switch ui_sounds on; --text never does.
        wcfg = cfg.get("wake", {}) or {}
        self.ui_sounds = False
        self.sounds = bool(wcfg.get("sounds", True))
        self.thinking_sound = bool(wcfg.get("thinking_sound", True))
        self.thinking_delay = float(wcfg.get("thinking_delay_seconds", 0.8))
        self.thinking_volume = float(wcfg.get("thinking_volume", 0.05))
        self._thinking = ThinkingCue(lambda: self.speaker.thinking(True, self.thinking_volume),
                                     lambda: self.speaker.thinking(False), delay=self.thinking_delay)
        if hasattr(brain, "on_tool"):
            brain.on_tool = lambda phase, name, args, result: self.bus.emit(
                "tool", phase=phase, name=name, args=args or {}, result=(result or "")[:1500])

    def state(self, state: str, **extra) -> None:
        self.bus.emit("state", state=state, **extra)

    def ui_sound(self, kind: str) -> None:
        """A little sound ("miss" etc.) in the voice modes, if sounds are on. Silent in --text."""
        if self.ui_sounds and self.sounds and hasattr(self.speaker, "chime"):
            self.speaker.chime(kind)

    def _arm_thinking(self, t_heard: float) -> None:
        """Soft thinking sound if her first word is slow to come (counted from when he finished)."""
        if self.ui_sounds and self.sounds and self.thinking_sound and hasattr(self.speaker, "thinking"):
            self._thinking.arm(max(0.0, self.thinking_delay - (time.perf_counter() - t_heard)))

    # ------------------------------------------------------------------ barge-in

    def interrupt(self, how: str = "voice") -> None:
        """He talked over her (called from the mic thread). She stops mid-word."""
        if not self._responding or self._cut.is_set():
            return
        self._cut.set()
        self._thinking.cancel()
        heard, unspoken = self.speaker.interrupt() if hasattr(self.speaker, "interrupt") else ("", [])
        self.cut_info = {"user": self._turn_user, "heard": heard, "unspoken": list(unspoken),
                         "full": None, "tools": [], "how": how}
        self.bus.emit("barge", how=how)
        self.state("listening")
        if how == "wake":
            self.speaker.chime("wake")

    def _log(self, user_text: str, reply: str, tools: list) -> None:
        if self.log is not None and reply:
            try:
                self.log.add(user_text, reply, tools)
            except OSError as e:
                print(f"[memory] couldn't write the conversation log: {e}")

    def settle_cut(self, info: dict) -> None:
        """He really did cut her off: the log gets what she actually said."""
        self._log(info["user"], info["heard"], info["tools"])

    def resume(self, info: dict) -> None:
        """False alarm (it was her own voice or a noise): finish what she was saying, from the start of
        the sentence she was in, and remember the whole reply."""
        rest = [c for c in info["unspoken"] if c.strip()]
        full = scrub(info.get("full") or "")
        if rest:
            self._turn_user = info["user"]
            self._cut.clear()
            self._responding = True
            self.speaker.begin()
            print(f"{CYAN}{self.name}:{RESET} {' '.join(rest)}")
            self.bus.emit("reply", text=" ".join(rest), tools=[])
            self.state("speaking")
            for c in rest:
                self.speaker.say(c)
            self.speaker.wait()
            self._responding = False
            if self._cut.is_set():          # cut off again, for real this time maybe
                return
        h = getattr(self.brain, "history", None)
        if full and h is not None:
            if h and h[-1].get("role") == "assistant" and len(h) >= 2 and h[-2].get("content") == info["user"]:
                h[-1]["content"] = full
            else:
                self.brain.remember(info["user"], full)
        self._log(info["user"], full or info["heard"], info["tools"])

    def announce(self, text: str) -> None:
        """Stella speaks up on her own (a timer finished, etc)."""
        print(f"\n{CYAN}{self.name}:{RESET} {text}")
        self.bus.emit("announce", text=text)
        self.state("speaking")
        self.speaker.chime("ding")      # a bell first, so a timer or alarm doesn't just start talking
        self.speaker.say(text)

    def shutdown_line(self) -> None:
        user = str(self.cfg["assistant"].get("user_name", "") or "")
        line = pick_sign_off(user, time.localtime().tm_hour)
        self.last_sign_off = line
        print(f"{CYAN}{self.name}:{RESET} {line}")
        self.bus.emit("reply", text=line, tools=[])
        self.state("offline")
        if getattr(self.speaker, "bundle_chars", 0):
            self.speaker.say(line)          # slower voices: one chunk, so there's no gap between sentences
        else:
            for sentence in re.split(r"(?<=[.!?])\s+", line):   # Kokoro: one at a time, so she pauses naturally
                self.speaker.say(sentence)
        self.speaker.wait()

    COPY_NUDGE = ("You just started to repeat one of your earlier replies word for word. Don't. "
                  "Answer what he just said, and nothing you've said before.")
    GATE_WORDS = 6     # ~0.2s of tokens: enough to recognize a replay, too little to notice the wait

    def _guarded_stream(self, user_text: str, earlier: list[str]):
        """The brain's reply, but if its first few words are a replay of an earlier reply, it's
        thrown away before anything is shown or spoken and she's asked once more, with a nudge.
        Turns where a tool ran are never retried (a retry would run the tool twice)."""
        stream = self.brain.stream_reply(user_text)
        held: list[str] = []
        for token in stream:
            held.append(token)
            if opening_words("".join(held)) >= self.GATE_WORDS or getattr(self.brain, "last_tool_calls", None):
                break
        else:
            yield from held          # short reply: the normal repeat filter still checks it
            return
        if not getattr(self.brain, "last_tool_calls", None) and is_copy("".join(held), earlier):
            stream.close()           # stops the brain mid-reply; this attempt never reaches history
            if self.cfg.get("debug", {}).get("timings", True):
                print("(she started replaying an earlier reply; asking again) ", end="", flush=True)
            yield from self.brain.stream_reply(user_text, nudge=self.COPY_NUDGE)
            return
        yield from held
        yield from stream

    def respond(self, user_text: str, t_heard: float, via: str = "voice") -> None:
        timings: dict[str, float] = {}

        def first_audio():
            self._thinking.cancel()       # her voice is starting: the thinking sound fades out now
            timings.setdefault("audio", time.perf_counter())
            self.state("speaking")

        self.speaker.on_first_audio = first_audio
        self._cut.clear()
        self.cut_info = None
        self._turn_user = user_text
        if hasattr(self.speaker, "begin"):
            self.speaker.begin()
        self._responding = True
        history_len = len(getattr(self.brain, "history", []))
        self._arm_thinking(t_heard)
        try:
            self._respond(user_text, t_heard, via, timings, history_len)
        finally:
            self._thinking.cancel()
            self._responding = False

    def _respond(self, user_text: str, t_heard: float, via: str, timings: dict, history_len: int) -> None:
        self.bus.emit("user", text=user_text, via=via)
        self.state("thinking")
        chunker = SentenceChunker(fast_start=getattr(self.speaker, "fast_start", True),
                                  bundle_chars=getattr(self.speaker, "bundle_chars", 0))
        print(f"{CYAN}{self.name}:{RESET} ", end="", flush=True)
        reply: list[str] = []
        # What she said recently: a sentence that's basically a repeat of one of these doesn't get said again.
        earlier = [m["content"] for m in getattr(self.brain, "history", [])[-12:] if m.get("role") == "assistant"]

        skipped: list[str] = []
        spoken = [0]

        def clean_chunk(chunk: str) -> str:
            """What's left of a chunk to say out loud. Checked sentence by sentence, because slower
            voices get several sentences bundled into one chunk and one bad sentence shouldn't take
            its neighbors down with it."""
            keep = []
            for sentence in re.split(r"(?<=[.!?])\s+", chunk):
                if not sentence.strip() or is_assistant_ism(sentence):
                    continue
                # A repeated line is a tic, unless a tool ran this turn ("Opening Spotify" twice is fine).
                if not getattr(self.brain, "last_tool_calls", None) and is_repeat(sentence, earlier):
                    skipped.append(sentence)
                    continue
                keep.append(sentence)
            if keep:
                spoken[0] += 1
            return " ".join(keep)

        late: list[str] = []          # chunks written after he cut her off (for picking back up)
        cut_deadline = None
        stream = self._guarded_stream(user_text, earlier)
        try:
            for token in stream:
                if self._cut.is_set():
                    # Cut off: stop speaking now, but let the brain finish its thought for a moment
                    # (silently), in case it was a false alarm and she should pick back up.
                    now = time.perf_counter()
                    if cut_deadline is None:
                        cut_deadline = now + 1.5
                        print(f" {DIM}[cut off]{RESET}", end="", flush=True)
                    if now > cut_deadline:
                        break
                    reply.append(token)
                    late.extend(chunker.feed(token))
                    continue
                timings.setdefault("token", time.perf_counter())
                print(token, end="", flush=True)
                reply.append(token)
                self.bus.emit("token", text=token)
                for chunk in chunker.feed(token):
                    chunk = clean_chunk(chunk)     # no "I'm here to help", no stuck catchphrases
                    if chunk:
                        self.speaker.say(chunk)
            if self._cut.is_set():
                late.extend(chunker.flush())
            else:
                for chunk in chunker.flush():
                    chunk = clean_chunk(chunk)
                    if chunk:
                        self.speaker.say(chunk)
                if not spoken[0] and skipped:   # everything was a repeat: say the least repetitive bit, not nothing
                    self.speaker.say(least_repeated(skipped, earlier))
            print()
        except Exception as e:
            stream.close()
            print(f"\n[brain] couldn't reach the LLM: {e}")
            print("[brain] Is Ollama (or KoboldCpp) running? Check llm.base_url and llm.model in config.yaml.\n")
            self.bus.emit("error", text="I can't reach my brain. Is Ollama running?")
            self._thinking.cancel()
            self.ui_sound("miss")
            return

        stream.close()     # if she was cut off, this also stops the brain mid-reply
        tools = [{"name": n, "args": a or {}, "result": (r or "")[:1500]}
                 for n, a, r in getattr(self.brain, "last_tool_calls", [])]
        if self._cut.is_set() and self.cut_info is not None:
            info = self.cut_info
            info["unspoken"] = info["unspoken"] + [c for c in late if c.strip()]
            info["full"] = "".join(reply).strip()
            info["tools"] = tools
            # She remembers only what she actually got out loud, not the rest of the reply.
            h = getattr(self.brain, "history", None)
            if h is not None:
                del h[history_len:]
                if hasattr(self.brain, "remember"):
                    self.brain.remember(user_text, info["heard"])
            self.bus.emit("reply", text=info["heard"], tools=tools, cut=True)
            self.speaker.wait()          # just the short fade-out
            return
        final = scrub("".join(reply).strip())
        if not getattr(self.brain, "last_tool_calls", None):
            final = drop_repeats(final, earlier)
        if not final:   # the brain answered with nothing at all: say so instead of going quiet
            print("(no reply)")
            print("[brain] The LLM sent back an empty reply. If this keeps happening, check llm.model and "
                  "llm.provider in config.yaml.")
            self.bus.emit("error", text="I drew a blank on that one. Try again?")
            self._thinking.cancel()
            self.ui_sound("miss")
        self.bus.emit("reply", text=final, tools=tools)
        self.speaker.wait()
        if self._cut.is_set() and self.cut_info is not None:
            # Cut off while she was saying the last of it: same deal, she remembers only what she said.
            info = self.cut_info
            info["full"], info["tools"] = final, tools
            h = getattr(self.brain, "history", None)
            if h is not None:
                del h[history_len:]
                if hasattr(self.brain, "remember"):
                    self.brain.remember(user_text, info["heard"])
            return
        self._log(user_text, final, tools)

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

def run_text(st: Stella, events: queue.Queue | None = None) -> None:
    """Type in the terminal or on the web page. Both land in one queue, handled in order."""
    events = events if events is not None else queue.Queue()
    toolbox = getattr(st.brain, "tools", None)
    if toolbox is not None:
        toolbox.set_announcer(lambda text: events.put(("announce", text)))

    def read_stdin():
        for line in sys.stdin:
            events.put(("typed", line.strip()))
        events.put(("eof", None))

    threading.Thread(target=read_stdin, daemon=True).start()
    st.state("ready")
    print("You: ", end="", flush=True)
    try:
        while True:
            try:
                kind, payload = events.get(timeout=0.25)
            except queue.Empty:
                continue
            if kind == "eof":
                print()
                return
            if kind == "announce":
                st.announce(payload)
                st.speaker.wait()
            elif kind == "listen":
                status("(the mic is off in --text mode)")
            elif kind in ("typed", "web") and payload:
                if kind == "web":
                    print(payload)
                if is_exit(payload, st.name):
                    st.shutdown_line()
                    return
                st.respond(payload, time.perf_counter(), via="typed")
            else:
                continue
            st.state("ready")
            print("You: ", end="", flush=True)
    except KeyboardInterrupt:
        print()


def run_push_to_talk(st: Stella, stt) -> None:
    from stella.audio import Microphone

    mic = Microphone(st.cfg["audio"])
    st.ui_sounds = True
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
                    st.ui_sound("miss")
                    continue
                t_end = time.perf_counter()
                user_text = stt.transcribe(audio)
                t_heard = time.perf_counter()
                if not user_text:
                    status("(couldn't make that out)\n")
                    st.ui_sound("miss")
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


def run_hands_free(st: Stella, stt, forced_wake: str | None, events: queue.Queue | None = None) -> None:
    from stella.listener import Listener
    from stella.vad import load_vad
    from stella.wake import NameMatcher

    cfg = st.cfg
    wcfg = cfg.get("wake", {}) or {}
    follow_up = float(wcfg.get("follow_up_seconds", 6))
    sounds = bool(wcfg.get("sounds", True))
    st.ui_sounds = True
    show_ignored = bool(wcfg.get("show_ignored", False))

    mode, detector = setup_wake(cfg, forced_wake)
    matcher = NameMatcher(wcfg.get("names") or [st.name])
    print("[boot] loading voice detector...")
    vad = load_vad()

    events = events if events is not None else queue.Queue()   # the web page puts things here too
    listener = Listener(
        events, vad, detector,
        wake_threshold=float(wcfg.get("threshold", 0.5)),
        near_threshold=float(wcfg["show_near_misses"]) if wcfg.get("show_near_misses") else None,
        vad_threshold=float((cfg.get("vad", {}) or {}).get("threshold", 0.5)),
        silence_seconds=float(cfg["audio"].get("silence_seconds", 0.6)),
        device=cfg["audio"].get("input_device"),
    )
    # Barge-in: she keeps listening while she talks, with her own voice subtracted from the mic.
    barge = str(wcfg.get("barge_in", "auto")).lower() not in ("off", "false", "no", "0")
    echo = None
    if barge and hasattr(st.speaker, "set_tap"):
        from stella.echo import make_echo
        echo = make_echo()
        if not st.speaker.set_tap(echo.reference):    # no audio out (text-only voice): nothing to cut off
            echo, barge = None, False
    else:
        barge = False
    listener.echo = echo
    listener.on_barge = st.interrupt if barge else None
    listener.start()
    if echo is not None and hasattr(echo, "delay_ms"):
        mic_latency = float(getattr(getattr(listener, "_stream", None), "latency", 0.0) or 0.0)
        echo.delay_ms = int((st.speaker.output_latency + mic_latency) * 1000) + 10
    if barge:
        how = ("echo canceller on" if getattr(echo, "available", False)
               else "no echo canceller: on speakers only the wake word cuts her off")
        print(f"[boot] talking over her: on ({how}; she works out speakers vs headphones by herself)")
    st.mic = listener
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
    st.bus.emit("mode", mode="hands-free", wake=mode,
                hint=f"Say \"Hey {st.name}\"" if mode == "oww" else f"Say \"{st.name}\"")

    def chime(kind: str) -> None:
        if sounds:
            st.speaker.chime(kind)

    def unhold() -> None:
        if hasattr(listener, "hold"):
            listener.hold(False)

    def go_idle() -> None:
        unhold()
        listener.idle()
        st.state("idle")
        status(f"(waiting for \"{st.name}\")")

    def listen(seconds: float) -> None:
        listener.capture(timeout=seconds)
        st.state("listening", seconds=seconds)

    def handle(text: str, t_heard: float, via: str = "voice") -> bool:
        """Returns False when it's time to shut down."""
        listener.pause()
        unhold()
        if is_exit(text, st.name):
            st.shutdown_line()
            return False
        if barge:
            listener.speaking()      # he can cut in from here on
        st.respond(text, t_heard, via=via)
        if st.cut_info is not None:  # he cut her off: the mic is already recording him
            return True
        listen(follow_up)   # conversation mode: keep listening for a follow-up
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
            if kind in ("typed", "web"):
                if payload and kind == "web":
                    print(f"You (web): {payload}")
                if payload and not handle(payload, time.perf_counter(), via="typed"):
                    return
                continue

            if kind == "remote":   # the keychain remote (stella/remote.py): wake, talk, release, stop
                if st.cut_info is not None:      # the button cut her off mid-reply: keep only what she said
                    info, st.cut_info = st.cut_info, None
                    st.settle_cut(info)
                if payload == "release":         # hold-to-talk let go: send it now
                    if getattr(listener, "finish", None) and listener.finish():
                        status("(remote: done talking)")
                    unhold()
                    continue
                if payload == "stop":
                    status("(remote: stop)")
                    chime("sleep")
                    go_idle()
                    continue
                listener.pause()
                chime("wake")
                if payload == "talk" and hasattr(listener, "hold"):
                    listener.hold(True)          # pauses don't end it while the button is held
                listen(REMOTE_LISTEN_SECONDS)
                status("listening... (remote" + (": let go when you're done)" if payload == "talk" else ")"))
                continue

            if kind == "listen":   # the page's mic button: tap to talk, tap again to send (or cancel)
                if getattr(listener, "finish", None) and listener.finish():
                    status("(mic button: done talking)")
                    continue
                listener.pause()
                chime("wake")
                listen(8.0)
                status("listening... (tap the mic again when you're done)")
                continue

            if kind == "announce":
                listener.pause()
                st.announce(payload)
                st.speaker.wait()
                go_idle()
                continue

            if kind == "wake":
                chime("wake")
                st.state("listening", seconds=5.0)
                st.bus.emit("wake", score=round(float(payload), 3))
                status(f"(wake word {payload:.2f}) listening...")
                continue

            if kind == "near":
                st.bus.emit("near", score=round(float(payload), 3), threshold=listener.wake_threshold)
                status(f"(almost woke: {payload:.2f}, threshold is {listener.wake_threshold:.2f})")
                continue

            if kind == "barge":
                status("(you cut in with her name; listening...)" if payload == "wake" else "(you cut in; listening...)")
                continue

            if kind == "echo":
                status("(she can hear herself through speakers: cut in by talking clearly, or say her name)"
                       if payload else "(headphones: she can't hear herself, so you can cut in any time)")
                continue

            if kind == "timeout" and st.cut_info is not None:
                # Cut off, but nobody actually said anything: a noise, or her own echo. Pick back up.
                info, st.cut_info = st.cut_info, None
                listener.false_alarm()
                status("(false alarm; picking back up)")
                if barge:
                    listener.speaking()
                st.resume(info)
                if st.cut_info is None:
                    listen(follow_up)
                continue

            if kind == "timeout":
                chime("sleep")
                go_idle()
                continue

            # "segment" (name mode: maybe for her) or "command" (definitely for her)
            if kind == "command":
                st.state("hearing")
            t_end = time.perf_counter()
            text = stt.transcribe(payload)
            t_heard = time.perf_counter()

            if kind == "command" and st.cut_info is not None:   # what he said when he cut her off
                info, st.cut_info = st.cut_info, None
                if info.get("how") != "wake" and is_own_echo(text, info["heard"], info["unspoken"]):
                    listener.false_alarm()
                    status(f"(that was my own voice{': ' + repr(text) if text else ''}; picking back up)")
                    if barge:
                        listener.speaking()
                    st.resume(info)
                    if st.cut_info is None:
                        listen(follow_up)
                    continue
                st.settle_cut(info)
                rest = matcher.match(text)
                if rest:                         # "Stella, wait..." -> "wait..."
                    text = rest
                if is_stop(text, st.name):
                    print(f"You: {text}")
                    status("(okay, quiet)")
                    listen(follow_up)
                    continue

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
                    listen(5.0)
                    status("listening...")
                    continue
                text = rest
            else:
                if not text:
                    status("(couldn't make that out)")
                    chime("miss")             # soft "didn't catch that" (she goes back to waiting)
                    go_idle()
                    continue
                rest = matcher.match(text)
                if rest == "":  # just "Stella?" during a follow-up: she's listening, not a question
                    chime("wake")
                    print(f"You: {text}")
                    listen(5.0)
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
    parser.add_argument("--no-web", action="store_true", help="don't start the web page")
    args = parser.parse_args()

    load_dotenv()
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"\n[config] {e}\n")
        return 1
    cfg.setdefault("wake", {})
    if args.quiet:
        cfg["tts"]["engine"] = "none"

    name = cfg["assistant"].get("name", "Stella")
    print(f"\n  ==== {name} :: booting ====\n")

    from stella.gpucheck import report as gpu_report
    gpu_report(base_url=cfg["llm"].get("base_url", "http://127.0.0.1:11434"))   # warns if KoboldCpp etc. are eating GPU memory
    watch = watch_settings(cfg["knowledge"])
    knowledge = KnowledgeBase(cfg["knowledge"].get("sources"), watch=watch)
    for src in cfg["knowledge"].get("sources") or []:
        if isinstance(src, dict) and src.get("path") and not Path(str(src["path"])).is_dir():
            print(f"[boot] notes: can't find the folder for '{src.get('name', 'notes')}': {src['path']}"
                  "\n[boot]   Check knowledge.sources in config.local.yaml (copy the path from File Explorer).")
    if watch and not Path(os.path.expandvars(os.path.expanduser(watch["path"]))).is_dir():
        print(f"[boot] notes: can't find your watch folder: {watch['path']}"
              "\n[boot]   Check knowledge.watch_folder in config.local.yaml (she'll start watching once it exists).")
    mcfg = cfg.get("memory", {}) or {}
    log = None
    if mcfg.get("conversations", True):
        log = ConversationLog(ROOT / "data" / "conversations",
                              user=cfg["assistant"].get("user_name", "You"), name=cfg["assistant"].get("name", "Stella"))
    writer = None
    if knowledge.sources and str(mcfg.get("vault_saves", "ask")) != "off":
        try:
            writer = VaultWriter(knowledge.sources[0][1], folder=str(mcfg.get("vault_folder", "Stella")))
        except ValueError as e:
            print(f"[boot] vault saves off: {e}")
    facts = FactStore(ROOT / "data" / "facts.md", max_facts=int(mcfg.get("max_facts", 40) or 40)) \
        if mcfg.get("facts", True) else None
    memory = Memory(log, writer, str(mcfg.get("vault_saves", "ask")), facts=facts,
                    session_gap_hours=float(mcfg.get("session_gap_hours", 2) or 2))
    if knowledge:
        knowledge.refresh()
        st_ = knowledge.stats()
        print(f"[boot] notes: {', '.join(st_['sources'])} ({st_['notes']} notes; {memory.describe()})")
        if knowledge.watch is not None:
            print(f"[boot] notes: watching {knowledge.watch[1]} for new notes and docs "
                  f"({st_['watched']} there now; checks every {watch['seconds']:g}s, read-only)")
    toolbox = ToolBox(cfg.get("tools", {}), knowledge=knowledge, memory=memory, data_dir=ROOT / "data")
    if toolbox.tools:
        print(f"[boot] tools: {', '.join(toolbox.tools)}")
    if "pulsar_play" in toolbox.tools:
        from stella.tools import pulsar
        print(f"[boot] music: {pulsar.check(cfg['tools'])}")
        clash = pulsar.port_clash(cfg)
        if clash:
            print(f"[boot] music: {clash}")
    if toolbox.missed_alarms:
        print(f"[boot] alarms: went off while Stella was closed (missed): {', '.join(toolbox.missed_alarms)}")
    if facts is not None:
        known = len(facts.all())
        print(f"[boot] memory: {known} fact{'s' if known != 1 else ''} about you (data/facts.md)"
              + (f", over the {facts.max_facts} limit, so only the first {facts.max_facts} are used"
                 if known > facts.max_facts else ""))
    print(f"[boot] connecting brain -> {cfg['llm'].get('model')} @ {cfg['llm'].get('base_url')}")
    brain = Brain(cfg["llm"], cfg["assistant"], tools=toolbox)
    brain.extra_prompt = voice_prompt(planned_tags(cfg["tts"]))   # can her voice laugh or sigh?
    brain.facts = facts                                             # what he asked her to remember
    if log is not None and float(mcfg.get("resume_hours", 6)) > 0:
        brain.history = log.recent(int(cfg["llm"].get("history_turns", 12)) // 2, float(mcfg.get("resume_hours", 6)))
        if brain.history:
            print(f"[boot] memory: picking up where you left off ({len(brain.history) // 2} recent exchanges)")
    print("[boot] warming up brain (loads the model into VRAM)...")
    t0 = time.perf_counter()
    try:
        brain.warmup()
        print(f"[boot] brain ready in {time.perf_counter() - t0:.1f}s")
    except Exception as e:
        print(f"[boot] brain warmup failed: {e}")
        print("[boot] Is Ollama (or KoboldCpp) running? Check llm.base_url and llm.model in config.yaml.")
    from stella.gpucheck import brain_on_gpu
    on_gpu = brain_on_gpu(cfg["llm"].get("base_url", "http://127.0.0.1:11434"), cfg["llm"].get("model", ""))
    if on_gpu is not None and on_gpu < 0.98:
        print(f"[boot] WARNING: only {on_gpu:.0%} of her brain fit on the GPU; the rest is running on your CPU.\n"
              "[boot]   She'll be very slow and your PC will lag. Close GPU-heavy apps (see the GPU memory line\n"
              "[boot]   above), then restart her. On a 12 GB card with Chatterbox, see docs/VOICES.md.")

    # The voice loads AFTER the brain, so the brain always gets the GPU first. (Loading Chatterbox
    # first could leave Qwen without room, and Ollama would quietly put part of it on the CPU.)
    print(f"[boot] loading voice ({cfg['tts'].get('engine', 'kokoro')})...")
    speaker = Speaker(cfg["tts"], cfg["audio"])
    if speaker.engine_name not in (cfg["tts"].get("engine", "kokoro"), "none"):
        print(f"[boot] voice: fell back to {speaker.engine_name}")
    if set(speaker.tags) != set(planned_tags(cfg["tts"])):   # fell back to a voice that can't laugh
        brain.extra_prompt = voice_prompt(speaker.tags)

    # ---- web page: see her, type to her, tap to talk (http://127.0.0.1:8765)
    inbox: queue.Queue = queue.Queue()
    bus, web = None, None
    webcfg = cfg.get("web", {}) or {}
    if webcfg.get("enabled", True) and not args.no_web and not args.ptt:
        from stella.tools.alarms import active as active_alarms
        from stella.tools.timers import active as active_timers
        from stella.web import Bus, LevelMeter, WebServer

        def countdowns() -> list:
            """Timers and alarms together, soonest first, for the page's Timers box."""
            return sorted(active_timers() + active_alarms(), key=lambda t: t["ends_at"])

        bus = Bus()

        def hello() -> dict:
            return {"name": name, "user": cfg["assistant"].get("user_name", ""),
                    "mode": "text" if args.text else "hands-free",
                    "notes": {**knowledge.stats(), "access": memory.describe()} if knowledge else None,
                    # Obsidian vault name, so the page can open a cited note in Obsidian (one vault only)
                    "vault": os.path.basename(str(knowledge.sources[0][1]).rstrip("/\\"))
                             if knowledge and len(knowledge.sources) == 1 else None,
                    "tools": list(toolbox.tools), "timers": countdowns(),
                    "model": cfg["llm"].get("model"), "theme": webcfg.get("theme", "eye"),
                    "voice": speaker.engine_name}

        web = WebServer(webcfg, bus, inbox, hello=hello, timers=countdowns)
        try:
            web.start()
            print(f"[boot] web page: {web.url}")
        except OSError as e:
            print(f"[boot] web page couldn't start on port {web.port} ({e}). Change web.port in config.local.yaml.")
            bus, web = None, None

    watcher = None
    if knowledge.watch is not None:
        def learned(names: list[str]) -> None:
            status(f"[notes] learned {', '.join(names)} (from your {knowledge.watch[0]})")
            if bus is not None:
                bus.emit("learned", files=names)
        watcher = FolderWatcher(knowledge, seconds=watch["seconds"], on_new=learned)
        watcher.start()

    st = Stella(cfg, brain, speaker, bus=bus, log=log)
    toolbox.set_announcer(st.announce)  # push-to-talk: speak right away (other modes queue it)
    if bus is not None:
        LevelMeter(bus, read_in=lambda: float(getattr(st.mic, "level", 0.0)),
                   read_out=lambda: float(getattr(speaker, "level", 0.0))).start()

    stt = None
    if not args.text:
        from stella.stt import Transcriber

        print(f"[boot] loading Whisper '{cfg['stt'].get('model')}'...")
        stt = Transcriber(cfg["stt"])
        print(f"[boot] Whisper running on {stt.device} ({stt.compute_type})")

    hands_free = not args.text and not args.ptt and cfg["wake"].get("mode", "auto") != "off"

    # ---- keychain remote (off by default): an ESP32 button on your Wi-Fi can wake her, hold-to-talk, stop
    remote = None
    rsettings = remote_settings(cfg)
    if rsettings is not None:
        if not hands_free:
            print("[boot] remote: only works hands-free (not with --text or --ptt), so it's off")
        else:
            def remote_press(action: str) -> None:
                if action in ("wake", "talk", "stop"):
                    st.interrupt("remote")       # mid-reply? she stops now (does nothing otherwise)
                inbox.put(("remote", action))

            try:
                remote = RemoteServer(rsettings, remote_press, status=lambda: {"state": st.bus.state})
                remote.start()
                lan = "your home network" if remote.host == "0.0.0.0" else remote.host
                print(f"[boot] remote: listening on port {remote.port} ({lan}; token required)")
            except (RemoteError, OSError) as e:
                print(f"[boot] remote: off ({e})")
                remote = None

    print(f"\n  ==== {name} online ====")
    print("  Say or type 'goodbye' to shut down. Ctrl+C to force quit.")
    if web is not None:
        print(f"  Open {web.url} to see her and type to her.")
        if webcfg.get("open_browser", True):
            import webbrowser
            threading.Timer(0.3, lambda: webbrowser.open(web.url)).start()
    user = str(cfg["assistant"].get("user_name", "") or "")
    hello_line = pick_greeting(user, time.localtime().tm_hour, resumed=bool(brain.history))
    print(f"{CYAN}{name}:{RESET} {hello_line}")
    if bus is not None:
        bus.emit("announce", text=hello_line)
    speaker.say(hello_line)
    speaker.wait()

    if args.text:
        print()
        run_text(st, inbox)
    elif hands_free:
        run_hands_free(st, stt, args.wake, inbox)
    else:
        print()
        run_push_to_talk(st, stt)

    st.state("offline")
    if watcher is not None:
        watcher.stop()
    if web is not None:
        time.sleep(0.3)  # let the page hear "offline"
        web.stop()
    if remote is not None:
        remote.stop()
    speaker.close()
    print(f"  ==== {name} offline ====")
    return 0


if __name__ == "__main__":
    sys.exit(main())
