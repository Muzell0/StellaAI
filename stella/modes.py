"""How you talk to her: typing (--text), push-to-talk (--ptt) and hands-free (the default)."""

from __future__ import annotations

import os
import queue
import sys
import threading
import time

from stella.config import ROOT
from stella.core import RESTART_LINE, Stella, is_exit, is_own_echo, is_stop, status

REMOTE_LISTEN_SECONDS = 10.0   # after a remote press: how long she waits for you to start talking


def files_of(payload) -> dict:
    """The files he attached to a message on her page (stella.web.WebText), as respond()'s keywords."""
    files = getattr(payload, "attachments", None)
    return {"attachments": files, "batch": getattr(payload, "batch", "")} if files else {}


def regen_files(again) -> dict:
    """respond()'s keywords for a Regenerate: the files on the message it's asking again, if any."""
    return {"attachments": again[2], "batch": again[3]} if len(again) > 3 and again[2] else {}


def read_stdin(events: queue.Queue, st: Stella | None = None) -> None:
    """Lines typed in the terminal go into the event queue (in the background); ("eof", None) at the end.
    Not in engine mode (st.console False): there's no console to type in, and an empty or closed stdin
    would read as "eof" and close her. There, her page and the mic are the only ways in."""
    if st is not None and not getattr(st, "console", True):
        return

    def pump():
        for line in sys.stdin or ():
            events.put(("typed", line.strip()))
        events.put(("eof", None))

    threading.Thread(target=pump, daemon=True).start()


def typed_answer(st: Stella, events: queue.Queue):
    """For --text: waits up to `seconds` for his next typed line (terminal or web page), or None."""
    def ask(seconds: float) -> str | None:
        st.state("ready")
        print("You: ", end="", flush=True)
        deadline = time.monotonic() + seconds
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                print()
                return None
            try:
                kind, payload = events.get(timeout=min(0.25, left))   # short waits keep Ctrl+C working
            except queue.Empty:
                continue
            if kind == "eof":
                print()
                return None
            if kind in ("typed", "web") and payload:
                if kind == "web":
                    print(payload)
                return payload
    return ask

def leave(st: Stella, reason) -> None:
    """The tray icon's Quit or Restart: the same sign-off as "goodbye". If she was cut off mid-reply
    to leave, the log keeps what she actually said."""
    if st.cut_info is not None:
        info, st.cut_info = st.cut_info, None
        st.settle_cut(info)
    st.exit_reason = "restart" if reason == "restart" else "quit"
    if reason == "engine":      # /api/quit from the program that started her: close quietly, no spoken goodbye
        st.state("offline")
        return
    st.shutdown_line(RESTART_LINE if st.exit_reason == "restart" else None)


def run_text(st: Stella, events: queue.Queue | None = None) -> None:
    """Type in the terminal or on the web page. Both land in one queue, handled in order."""
    events = events if events is not None else queue.Queue()
    toolbox = getattr(st.brain, "tools", None)
    if toolbox is not None:
        toolbox.set_announcer(lambda text: events.put(("announce", text)))

    read_stdin(events, st)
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
            if kind == "quit":
                print()
                leave(st, payload)
                return
            if kind == "announce":
                st.announce(payload)
                st.speaker.wait()
            elif kind == "listen":
                status("(the mic is off in --text mode)")
            elif kind == "chat":          # her page: open, start or delete a chat (between turns, never mid-reply)
                st.chat_command(payload)
            elif kind == "stop":          # her page's Stop button (the reply already stopped; nothing else to do)
                pass
            elif kind == "model":         # her page's model picker: switch brains between replies
                st.switch_model(payload)
            elif kind == "regen":         # her page's Regenerate: ask his last message again
                again = st.take_regenerate()
                if again:
                    print(again[0])
                    st.respond(again[0], time.perf_counter(), via=again[1], **regen_files(again))
            elif kind in ("typed", "web") and payload:
                if kind == "web":
                    print(payload)
                if is_exit(payload, st.name) and not files_of(payload):
                    st.sign_off(typed_answer(st, events))
                    return
                st.respond(payload, time.perf_counter(), via=getattr(payload, "via", "typed"), **files_of(payload))
            else:
                continue     # includes "mute" from the tray icon: no mic in --text mode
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
            try:
                st.sign_off(ptt_answer(mic, stt))
            except KeyboardInterrupt:
                print()
            return
        st.respond(user_text, t_heard)


def ptt_answer(mic, stt):
    """For --ptt: his answer the usual way (Enter then talk, or type it), or None if he doesn't start
    within `seconds`. input() can't time out, so it runs on a helper thread."""
    def ask(seconds: float) -> str | None:
        started, box = threading.Event(), queue.Queue()

        def one_turn() -> None:
            try:
                typed = input(f"[Enter] to talk, or type your answer ({seconds:g}s): ").strip()
                started.set()
                if typed:
                    box.put(typed)
                    return
                print("  listening...")
                audio = mic.record_utterance()
                text = stt.transcribe(audio) if audio is not None else ""
                if text:
                    print(f"You: {text}")
                box.put(text or None)
            except Exception:       # EOF, a mic error...: no answer
                box.put(None)

        threading.Thread(target=one_turn, daemon=True, name="goodbye-answer").start()
        deadline = time.monotonic() + seconds
        while True:
            try:
                return box.get(timeout=0.25)      # short waits keep Ctrl+C working on Windows
            except queue.Empty:
                pass
            if not started.is_set() and time.monotonic() > deadline:
                print()
                return None
            if time.monotonic() > deadline + 60:  # talking, but Whisper never came back
                return None
    return ask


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


def early_seconds(cfg: dict) -> float | None:
    """How long a pause before Whisper starts on what he's said (stt.early_transcribe), or None.
    About 40% of silence_seconds: long enough that a breath between words rarely sets it off,
    short enough to save most of Whisper's time."""
    if not (cfg.get("stt", {}) or {}).get("early_transcribe", True):
        return None
    silence = float((cfg.get("audio", {}) or {}).get("silence_seconds", 0.6))
    early = round(max(0.15, silence * 0.4), 3)
    return early if early < silence else None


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
    from stella.clap import clap_settings, make_clap
    clap = make_clap(wcfg)
    show_claps = bool(wcfg.get("show_claps", False))
    matcher = NameMatcher(wcfg.get("names") or [st.name])
    print("[boot] loading voice detector...")
    vad = load_vad()

    events = events if events is not None else queue.Queue()   # the web page puts things here too
    early = early_seconds(cfg)    # start Whisper when he pauses, before we're sure he's done
    listener = Listener(
        events, vad, detector,
        wake_threshold=float(wcfg.get("threshold", 0.5)),
        near_threshold=float(wcfg["show_near_misses"]) if wcfg.get("show_near_misses") else None,
        vad_threshold=float((cfg.get("vad", {}) or {}).get("threshold", 0.5)),
        silence_seconds=float(cfg["audio"].get("silence_seconds", 0.6)),
        device=cfg["audio"].get("input_device"),
        early_seconds=early,
        clap=clap,
    )
    listener.clap_debug = show_claps
    if clap is not None:
        cs = clap_settings(wcfg)
        print(f"[boot] clap wake: on (clap twice, {cs['gap'][0]:g} to {cs['gap'][1]:g} s apart; "
              f"sensitivity {cs['label']}; never while she's talking)")
    ears = stt
    if early and stt is not None:
        from stella.stt import EarlyTranscriber
        ears = EarlyTranscriber(stt)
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

    read_stdin(events, st)

    if mode == "oww":
        how = f"say \"Hey {st.name}\" (wake word model: {detector.name})"
    else:
        how = f"say \"{st.name}, ...\" or \"Hey {st.name}, ...\" in one breath"
    if clap is not None:
        how += ", or clap twice"
    print(f"\n  Hands-free: {how}. Or just type and press Enter.\n")
    hint = f"Say \"Hey {st.name}\"" if mode == "oww" else f"Say \"{st.name}\""
    st.bus.emit("mode", mode="hands-free", wake=mode, clap=clap is not None,
                hint=hint + (" or clap twice" if clap is not None else ""))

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

    def answer(seconds: float) -> str | None:
        """After "goodbye": listen for his answer to her one question, like a follow-up (spoken or
        typed). None if he doesn't say anything."""
        listen(seconds)
        status(f"(listening for your answer for {seconds:g}s...)")
        deadline = time.monotonic() + seconds + 60     # in case the mic never reports back
        try:
            while time.monotonic() < deadline:
                try:
                    kind, payload = events.get(timeout=0.25)
                except queue.Empty:
                    continue
                if kind == "eof":
                    return None
                if kind in ("typed", "web"):
                    if not payload:
                        continue
                    if kind == "web":
                        print(f"You (web): {payload}")
                    return payload
                if kind == "early":
                    if hasattr(ears, "start"):
                        ears.start(payload)
                    continue
                if kind == "timeout":
                    if hasattr(ears, "clear"):
                        ears.clear()
                    return None
                if kind == "listen":           # the page's mic button: tap again to send now
                    if getattr(listener, "finish", None):
                        listener.finish()
                    continue
                if kind == "remote":           # the keychain remote works for answering too
                    if payload == "stop":
                        return None
                    if payload == "release":
                        if getattr(listener, "finish", None):
                            listener.finish()
                        continue
                    if payload == "talk" and hasattr(listener, "hold"):
                        listener.hold(True)
                    listen(seconds)
                    continue
                if kind in ("command", "segment"):
                    text = ears.transcribe(payload)
                    rest = matcher.match(text) if text else None
                    if rest:                   # "Stella, yes" -> "yes"
                        text = rest
                    if text:
                        print(f"You: {text}")
                    return text or None
                # anything else (a timer going off, the wake meter): she's on her way out
            return None
        finally:
            listener.pause()                   # she doesn't hear her own next line
            unhold()

    def follow_up_window() -> None:
        """After she answers, keep listening for a reply without her name (unless the mic is muted)."""
        if st.muted:
            go_idle()
            return
        listen(follow_up)
        status(f"(listening for a follow-up for {follow_up:g}s...)")

    def handle(text: str, t_heard: float, via: str = "voice", files: dict | None = None) -> bool:
        """Returns False when it's time to shut down. files: what he attached on her page (files_of)."""
        listener.pause()
        unhold()
        if is_exit(text, st.name) and not files:
            st.sign_off(answer)
            return False
        if barge:
            listener.speaking()      # he can cut in from here on
        st.respond(text, t_heard, via=via, **(files or {}))
        if st.cut_info is not None:  # he cut her off: the mic is already recording him
            return True
        follow_up_window()  # conversation mode: keep listening for a follow-up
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
            if kind == "quit":            # the tray icon's Quit or Restart
                listener.pause()
                leave(st, payload)
                return
            if kind == "mute":            # the tray icon's Mute mic (payload None = flip it)
                st.set_muted(not st.muted if payload is None else bool(payload))
                if st.cut_info is None:
                    go_idle()
                continue
            if kind in ("typed", "web"):
                if payload and kind == "web":
                    print(f"You (web): {payload}")
                if payload and not handle(payload, time.perf_counter(), via=getattr(payload, "via", "typed"),
                                          files=files_of(payload)):
                    return
                continue

            if kind == "model":           # her page's model picker: switch brains between replies
                st.switch_model(payload)
                continue

            if kind == "chat":            # her page: open, start or delete a chat (between turns, never mid-reply)
                st.chat_command(payload)
                continue

            if kind == "stop":            # her page's Stop button: she already stopped; stop listening too
                if st.cut_info is not None:
                    info, st.cut_info = st.cut_info, None
                    st.settle_cut(info)
                go_idle()
                continue

            if kind == "regen":           # her page's Regenerate: ask his last message again
                again = st.take_regenerate()
                if again:
                    print(f"You (again): {again[0]}")
                    if not handle(again[0], time.perf_counter(), via=again[1], files=regen_files(again)):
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

            if kind == "clap":   # double clap (wake.clap): same as the wake word
                chime("wake")
                st.state("listening", seconds=5.0)
                st.bus.emit("wake", score=1.0, via="clap")
                status("(double clap) listening...")
                continue

            if kind == "clap_note":   # wake.show_claps: what the clap detector made of a sharp sound
                status(f"(clap check: {payload})")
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

            if kind == "early":   # he paused: get Whisper going while we wait to be sure he's done
                if hasattr(ears, "start"):
                    ears.start(payload)
                continue

            if kind == "timeout" and hasattr(ears, "clear"):
                ears.clear()

            if kind == "timeout" and st.cut_info is not None:
                # Cut off, but nobody actually said anything: a noise, or her own echo. Pick back up.
                info, st.cut_info = st.cut_info, None
                listener.false_alarm()
                status("(false alarm; picking back up)")
                if barge:
                    listener.speaking()
                st.resume(info)
                if st.cut_info is None:
                    follow_up_window()
                continue

            if kind == "timeout":
                chime("sleep")
                go_idle()
                continue

            # "segment" (name mode: maybe for her) or "command" (definitely for her)
            if kind == "command":
                st.state("hearing")
            t_end = time.perf_counter()
            text = ears.transcribe(payload)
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
                        follow_up_window()
                    continue
                st.settle_cut(info)
                rest = matcher.match(text)
                if rest:                         # "Stella, wait..." -> "wait..."
                    text = rest
                if is_stop(text, st.name):
                    print(f"You: {text}")
                    status("(okay, quiet)")
                    follow_up_window()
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

