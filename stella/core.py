"""What turns his words into her spoken reply: the Stella class, shared by every mode, plus the little
word checks around it (is that "stop"? "goodbye"? her own voice coming back through the speakers?)."""

from __future__ import annotations

import random
import re
import threading
import time
from typing import TYPE_CHECKING

from stella.attachments import summary
from stella.brain import explain_error, format_stats
from stella.chats import with_files
from stella.sounds import ThinkingCue
from stella.style import (_words, drop_repeats, is_assistant_ism, is_copy, is_repeat, least_repeated,
                          opening_words, scrub)
from stella.text import SentenceChunker
from stella.web import NullBus

if TYPE_CHECKING:
    from stella.brain import Brain
    from stella.speak import Speaker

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


RESTART_LINE = "Restarting. Back in a sec."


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
        self.farewell = None                 # stella.goodbye.Farewell: the "save tonight's chat?" offer (set by main)
        self.chats = None                    # stella.chats.ChatSession: the chat open on her page (set by main)
        self._turn_via = "voice"
        self._turn_files: list = []          # files he attached on her page this turn (stella.attachments.Attachment)
        self._turn_batch = ""                # ...and the id of their saved folder
        self.data_dir = None                 # her data folder (set by main): where a model pick is remembered
        self._shown: list[str] = []          # her reply so far, as the page shows it (for the page's Stop button)
        self.muted = False            # the tray icon's Mute mic: she isn't listening for her name
        self.exit_reason = "quit"     # "restart" when the tray icon's Restart ended the session
        self.console = True           # False in engine mode (--engine): nothing reads the console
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

    BUSY_STATES = ("hearing", "thinking", "speaking")

    def busy(self) -> bool:
        """Would stopping her now lose something? Mid-reply, working out what he said, or talking.
        (Saving is tracked separately, in stella/busy.py.) Reads flags only, so it's instant."""
        return bool(self._responding) or getattr(self.bus, "state", "") in self.BUSY_STATES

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
        """He talked over her (called from the mic thread). She stops mid-word.
        how="page" is the Stop button on her page: she stops, keeps what the page already showed, and
        doesn't start listening (it's a stop, not a cut-in)."""
        if not self._responding or self._cut.is_set():
            return
        self._cut.set()
        self._thinking.cancel()
        heard, unspoken = self.speaker.interrupt() if hasattr(self.speaker, "interrupt") else ("", [])
        if how == "page":
            shown = scrub("".join(self._shown).strip())
            heard = shown + ("..." if shown and not shown.endswith((".", "!", "?", "...")) else "")
        self.cut_info = {"user": self._turn_user, "heard": heard, "unspoken": list(unspoken),
                         "full": None, "tools": [], "how": how, "via": self._turn_via,
                         "files": summary(self._turn_files), "batch": self._turn_batch}
        self.bus.emit("barge", how=how)
        if how != "page":
            self.state("listening")
        if how == "wake":
            self.speaker.chime("wake")

    def _log(self, user_text: str, reply: str, tools: list, via: str = "voice", cut: bool = False,
             files=None, batch: str = "") -> None:
        if self.log is not None and reply:
            try:
                self.log.add(with_files(user_text, files), reply, tools)
            except OSError as e:
                print(f"[memory] couldn't write the conversation log: {e}")
        if self.chats is not None:
            try:
                self.chats.record(user_text, reply, tools, via=via, cut=cut, files=files, batch=batch)
            except (OSError, ValueError) as e:
                print(f"[chats] couldn't save that to the chat: {e}")

    def settle_cut(self, info: dict) -> None:
        """He really did cut her off: the log gets what she actually said."""
        self._log(info["user"], info["heard"], info["tools"], via=info.get("via", "voice"), cut=True,
                  files=info.get("files"), batch=info.get("batch", ""))

    # ------------------------------------------------------------------ her page's chats

    def chat_command(self, payload) -> None:
        """Open, start or delete a chat (from her page, through the queue, so never mid-reply)."""
        if self.chats is not None:
            self.chats.command(payload)

    def take_regenerate(self) -> tuple | None:
        """Her page's Regenerate: (what he said last, how, the files he attached, their batch id), with her
        last reply dropped from the chat and from her memory, ready to ask again. The files are read back
        from their saved copies. None when there's nothing to redo."""
        if self.chats is None:
            return None
        got = self.chats.take_for_regenerate()
        if got is None:
            return None
        extra = getattr(self.chats, "regen_files", None) or {}
        batch = str(extra.get("batch") or "")
        files: list = []
        if batch and extra.get("files") and self.data_dir is not None:
            from stella.attachments import Limits, reload
            try:
                files = reload(self.brain, self.data_dir, batch, Limits.from_config(self.cfg))
            except Exception as e:  # noqa: BLE001  a missing file never stops a regenerate
                print(f"[attachments] couldn't read the files back for Regenerate: {e}")
        return got[0], got[1], files, batch if files else ""

    # ------------------------------------------------------------------ her brain, picked on her page

    def switch_model(self, name: str) -> dict:
        """The model picker on her page (through the queue, so never mid-reply): switch her brain, remember
        the pick, and tell the page how the warm-up goes."""
        from stella.models import switch_model
        try:
            result = switch_model(self.brain, str(name or ""), self.data_dir)
        except Exception as e:  # noqa: BLE001  a failed switch leaves her on the old model
            result = {"ok": False, "model": getattr(self.brain, "model", ""), "reason": f"couldn't switch: {e}",
                      "warming": False}
        warm = getattr(self.brain, "warm_state", "") if result.get("warming") else ("ready" if result.get("ok") else "")
        self.bus.emit("model", ok=bool(result.get("ok")), model=result.get("model", ""),
                      previous=result.get("previous", ""), reason=result.get("reason", ""), warm=warm or "ready")
        if result.get("ok"):
            status(f"[brain] switched to {result['model']}" + (" (warming up)" if result.get("warming") else ""))
        else:
            status(f"[brain] didn't switch: {result.get('reason')}")
        if result.get("warming"):
            threading.Thread(target=self._watch_warmup, args=(result["model"],), daemon=True,
                             name="brain-warm-watch").start()
        return result

    def _watch_warmup(self, model: str, seconds: float = 600.0, every: float = 0.25) -> None:
        """Tell the page when the new model is loaded (or why it couldn't be)."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            state = str(getattr(self.brain, "warm_state", "") or "")
            if getattr(self.brain, "model", model) != model:
                return                          # switched again since: that switch reports its own
            if state and state != "warming":
                self.bus.emit("model", ok=True, model=model, warm=state, reason="")
                if state.startswith("failed"):
                    status(f"[brain] {model} couldn't warm up: {state[len('failed: '):]}")
                return
            time.sleep(every)

    def resume(self, info: dict) -> None:
        """False alarm (it was her own voice or a noise): finish what she was saying, from the start of
        the sentence she was in, and remember the whole reply."""
        rest = [c for c in info["unspoken"] if c.strip()]
        full = scrub(info.get("full") or "")
        remembered = with_files(info["user"], info.get("files"))
        if rest:
            self._turn_user = info["user"]
            self._turn_via = info.get("via", "voice")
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
            if h and h[-1].get("role") == "assistant" and len(h) >= 2 and h[-2].get("content") == remembered:
                h[-1]["content"] = full
            else:
                self.brain.remember(remembered, full)
        self._log(info["user"], full or info["heard"], info["tools"], via=info.get("via", "voice"),
                  files=info.get("files"), batch=info.get("batch", ""))

    def announce(self, text: str) -> None:
        """Stella speaks up on her own (a timer finished, etc)."""
        print(f"\n{CYAN}{self.name}:{RESET} {text}")
        self.bus.emit("announce", text=text)
        if self.chats is not None:
            try:
                self.chats.announce(text)
            except (OSError, ValueError):
                pass
        self.state("speaking")
        self.speaker.chime("ding")      # a bell first, so a timer or alarm doesn't just start talking
        self.speaker.say(text)

    def set_muted(self, on: bool) -> None:
        """Mute or unmute the mic (the main loop calls this; the tray icon asks for it through the queue)."""
        self.muted = bool(on)
        if self.mic is not None and hasattr(self.mic, "muted"):
            self.mic.muted = self.muted
        self.bus.emit("mute", on=self.muted)
        status("(mic muted: she won't hear her name until you unmute it. Typing still works.)" if self.muted
               else "(mic on again)")

    def say_line(self, line: str, state: str = "speaking") -> None:
        """Say one fixed line (not from the brain) and wait until she's done saying it."""
        print(f"{CYAN}{self.name}:{RESET} {line}")
        self.bus.emit("reply", text=line, tools=[])
        self.state(state)
        if getattr(self.speaker, "bundle_chars", 0):
            self.speaker.say(line)          # slower voices: one chunk, so there's no gap between sentences
        else:
            for sentence in re.split(r"(?<=[.!?])\s+", line):   # Kokoro: one at a time, so she pauses naturally
                self.speaker.say(sentence)
        self.speaker.wait()

    def shutdown_line(self, line: str | None = None) -> None:
        user = str(self.cfg["assistant"].get("user_name", "") or "")
        line = line or pick_sign_off(user, time.localtime().tm_hour)
        self.last_sign_off = line
        self.say_line(line, state="offline")

    def sign_off(self, ask=None) -> None:
        """He said goodbye. After a long chat she may offer to save it as a note first (stella/goodbye.py;
        `ask(seconds)` gets his answer, or None). Then the usual sign-off. Ctrl+C skips all of it."""
        offer = getattr(self, "farewell", None)
        if offer is not None and ask is not None:
            offer.run(self, ask)            # never raises (except Ctrl+C): shutting down always wins
        self.shutdown_line()

    COPY_NUDGE = ("You just started to repeat one of your earlier replies word for word. Don't. "
                  "Answer what he just said, and nothing you've said before.")
    GATE_WORDS = 6     # ~0.2s of tokens: enough to recognize a replay, too little to notice the wait

    def _guarded_stream(self, user_text: str, earlier: list[str], attachments=None):
        """The brain's reply, but if its first few words are a replay of an earlier reply, it's
        thrown away before anything is shown or spoken and she's asked once more, with a nudge.
        Turns where a tool ran are never retried (a retry would run the tool twice).
        Files he attached go with both tries (the retry is the same turn)."""
        files = {"attachments": attachments} if attachments else {}
        stream = self.brain.stream_reply(user_text, **files)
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
            yield from self.brain.stream_reply(user_text, nudge=self.COPY_NUDGE, **files)
            return
        yield from held
        yield from stream

    def _keep_only_heard(self, user_text: str, heard: str, history_len: int) -> None:
        """Cut off mid-reply: she remembers only what she actually got out loud, not the rest (and, when he
        attached files, "[attached: name]" after his words, like a finished turn)."""
        h = getattr(self.brain, "history", None)
        if h is not None:
            del h[history_len:]
            if hasattr(self.brain, "remember"):
                self.brain.remember(with_files(user_text, summary(self._turn_files)), heard)

    def respond(self, user_text: str, t_heard: float, via: str = "voice", attachments=None,
                batch: str = "") -> None:
        """attachments: files he attached on her page (stella.attachments.Attachment), batch: their saved
        folder's id. Voice turns never have any."""
        timings: dict[str, float] = {}

        def first_audio():
            self._thinking.cancel()       # her voice is starting: the thinking sound fades out now
            timings.setdefault("audio", time.perf_counter())
            self.state("speaking")

        self.speaker.on_first_audio = first_audio
        self._cut.clear()
        self.cut_info = None
        self._turn_user = user_text
        self._turn_via = via
        self._turn_files = list(attachments or [])
        self._turn_batch = str(batch or "") if self._turn_files else ""
        self._shown = []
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
        files = summary(self._turn_files)
        if files:
            self.bus.emit("user", text=user_text, via=via, files=files, batch=self._turn_batch)
        else:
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
        stream = self._guarded_stream(user_text, earlier, self._turn_files)
        try:
            for token in stream:
                if self._cut.is_set():
                    if (self.cut_info or {}).get("how") == "page":
                        break                      # the Stop button: no false alarms, stop the brain now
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
                self._shown.append(token)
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
            line, hint = explain_error(e, getattr(self.brain, "model", ""))
            print(f"\n[brain] {line}")
            print(f"[brain] {hint}\n")
            self.bus.emit("error", text="I can't reach my brain. Is Ollama running?")
            self._thinking.cancel()
            self.ui_sound("miss")
            self._log(user_text, "", [], via=via,     # his message stays in the chat, so he can send it again
                      files=files, batch=self._turn_batch)
            return

        stream.close()     # if she was cut off, this also stops the brain mid-reply
        tools = [{"name": n, "args": a or {}, "result": (r or "")[:1500]}
                 for n, a, r in getattr(self.brain, "last_tool_calls", [])]
        if self._cut.is_set() and self.cut_info is not None:
            info = self.cut_info
            info["unspoken"] = info["unspoken"] + [c for c in late if c.strip()]
            info["full"] = "".join(reply).strip()
            info["tools"] = tools
            self._keep_only_heard(user_text, info["heard"], history_len)
            self.bus.emit("reply", text=info["heard"], tools=tools, cut=True)
            self.speaker.wait()          # just the short fade-out
            if info.get("how") == "page":  # the Stop button is never a false alarm: settle it now
                self.cut_info = None
                self.settle_cut(info)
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
            self._keep_only_heard(user_text, info["heard"], history_len)
            if info.get("how") == "page":
                self.cut_info = None
                self.settle_cut(info)
            return
        self._log(user_text, final, tools, via=via, files=files, batch=self._turn_batch)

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
