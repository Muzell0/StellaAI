"""Stella: a local, voice-driven AI assistant.

    python main.py            hands-free: say "Hey Stella" (or "Stella, ...") and talk. You can also type.
    python main.py --ptt      push-to-talk: press Enter, then talk (the Phase 1 way)
    python main.py --text     text only: type to her (great for testing)
    python main.py --quiet    no voice output, text replies only

    python main.py --wake name   force the Whisper name check ("Stella, what time is it?")
    python main.py --wake oww    force the trained wake word model (models/hey_stella.onnx)
    python main.py --no-web      don't start her web page (http://127.0.0.1:8766)
    python main.py --no-browser  start her page but don't open it (what start-with-Windows uses)
    python main.py --window      open her page in its own app window (the default on Windows: web.open_as)
    python main.py --browser     open her page in a normal browser tab instead
    python main.py --no-tray     no icon by the clock this time (tray.enabled in config.yaml turns it off for good)

    python main.py --engine      started by another program (a hub): no window, no console input; her page,
                                 /api/ping and /api/quit still work (stella/standard.py)
    python main.py --no-update   accepted and ignored here (only launch.py, which Stella.exe runs, updates her)

Her data (chats, memory, settings) lives in %APPDATA%\\Stella on Windows, data/ elsewhere (stella/paths.py).
"""

from __future__ import annotations

import argparse
import os
import queue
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

from stella import busy as saving
from stella.brain import Brain
from stella.config import ROOT, ConfigError, load_config
from stella.core import CYAN, RESET, Stella, status, voice_prompt
from stella.goodbye import Farewell
from stella.knowledge import FolderWatcher, KnowledgeBase, watch_settings
from stella.memory import ConversationLog, FactStore, Memory, VaultWriter
from stella.modes import run_hands_free, run_push_to_talk, run_text
from stella.remote import RemoteError, RemoteServer, remote_settings
from stella.semantic import build_semantic
from stella.speak import Speaker
from stella.style import pick_greeting
from stella.tools import ToolBox
from stella.voices import planned_tags

ENGINE_TOKEN = ""       # /api/quit's key, taken out of the environment at start (stella/standard.py)
RESTART_CODE = 75      # exit code that asks launch.py to start her again (the tray icon's Restart)
QUIT_GRACE_SECONDS = 30   # after Quit or Restart on the tray icon: longest wait for her to sign off


# ---------------------------------------------------------------------- boot

def tune_ears(stt, cfg: dict) -> None:
    """Tell Whisper which names to expect (stella/bias.py). The config's words go in now; app names
    are looked up in the background (Windows can take a few seconds to list them) and added after."""
    from stella import bias

    first = bias.config_words(cfg)
    stt.hotwords = bias.build(first) or None
    if not (cfg.get("stt", {}) or {}).get("bias_apps", True):
        return

    def add_apps() -> None:
        apps = bias.installed_apps()
        if apps:
            stt.hotwords = bias.build(first, apps) or None

    threading.Thread(target=add_apps, daemon=True, name="stt-bias").start()


def main() -> int:
    parser = argparse.ArgumentParser(description="Stella local voice assistant")
    parser.add_argument("--text", action="store_true", help="type instead of using the mic")
    parser.add_argument("--ptt", action="store_true", help="push-to-talk: press Enter, then talk")
    parser.add_argument("--wake", choices=["auto", "oww", "name"], default=None, help="how she knows you're talking to her")
    parser.add_argument("--quiet", action="store_true", help="don't speak replies out loud")
    parser.add_argument("--config", default=None, help="path to a config file")
    parser.add_argument("--no-web", action="store_true", help="don't start the web page")
    parser.add_argument("--no-browser", action="store_true", help="start the web page, but don't open it")
    parser.add_argument("--no-tray", action="store_true", help="don't show the icon by the clock")
    parser.add_argument("--window", action="store_true", help="open her page in its own app window")
    parser.add_argument("--browser", action="store_true", help="open her page in a normal browser tab")
    parser.add_argument("--engine", action="store_true",
                        help="started by another program: no window, no console input (ping reports engine)")
    parser.add_argument("--no-update", action="store_true", help="accepted for launch.py's sake; main.py never updates")
    args = parser.parse_args()

    load_dotenv()
    global ENGINE_TOKEN
    from stella import paths, standard
    ENGINE_TOKEN = standard.take_engine_token()     # before anything she starts could inherit it
    if args.engine and args.ptt:
        print("[boot] --ptt needs a console to press Enter in, so engine mode runs hands-free instead")
        args.ptt = False
    said: list[str] = []
    DATA = paths.prepare(log=said.append)   # her private files: never in the app folder on Windows
    if args.engine:
        logged = standard.log_to_file(DATA / "logs")
        if logged:
            print(f"[boot] engine mode: no window; everything below is also in {logged}")
    for line in said:        # the data folder's news (a first-run copy), after the log is set up
        print(line)

    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"\n[config] {e}\n")
        return 1
    cfg.setdefault("wake", {})
    if args.quiet:
        cfg["tts"]["engine"] = "none"

    name = cfg["assistant"].get("name", "Stella")
    webcfg = cfg.get("web", {}) or {}
    from stella import appwindow
    open_how = "window" if args.window else "browser" if args.browser else appwindow.open_as(webcfg)
    if args.engine and (args.no_web or not webcfg.get("enabled", True)):
        print("[boot] engine mode needs her page (its ping and quit), so it's on this time")
        args.no_web, webcfg["enabled"] = False, True
    # Already running on this PC (say, started by a hub with no window)? Show that copy instead of a second one.
    port = int(webcfg.get("port", standard.DEFAULT_PORT) or standard.DEFAULT_PORT)
    if webcfg.get("enabled", True) and not args.no_web and standard.running(port, timeout=0.5):
        url = standard.local_url(port)
        if args.engine or args.no_browser:
            print(f"\n[boot] {name} is already running at {url}, so this copy isn't starting.")
            return 0
        shown = appwindow.open_page(url + "/", open_how, DATA)
        print(f"\n[boot] {name} is already running at {url}, so this copy isn't starting"
              + ("; her page is open." if shown != "none" else "."))
        return 0
    print(f"\n  ==== {name} :: booting ====\n")
    print(f"[boot] data: {DATA}")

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
        log = ConversationLog(DATA / "conversations",
                              user=cfg["assistant"].get("user_name") or "You", name=cfg["assistant"].get("name", "Stella"))
    writer = None
    if knowledge.sources and str(mcfg.get("vault_saves", "ask")) != "off":
        try:
            writer = VaultWriter(knowledge.sources[0][1], folder=str(mcfg.get("vault_folder", "Stella")))
        except ValueError as e:
            print(f"[boot] vault saves off: {e}")
    facts = FactStore(DATA / "facts.md", max_facts=int(mcfg.get("max_facts", 40) or 40)) \
        if mcfg.get("facts", True) else None
    memory = Memory(log, writer, str(mcfg.get("vault_saves", "ask")), facts=facts,
                    session_gap_hours=float(mcfg.get("session_gap_hours", 2) or 2))
    if knowledge:
        # Meaning search (knowledge.semantic): only if Ollama already has the embedding model. One quick
        # look at Ollama here; the index itself builds in the background, so boot doesn't wait for it.
        knowledge.semantic, sem_line = build_semantic(cfg["knowledge"], cfg["llm"], DATA / "embeddings", say=status)
        knowledge.refresh()
        st_ = knowledge.stats()
        print(f"[boot] notes: {', '.join(st_['sources'])} ({st_['notes']} notes; {memory.describe()})")
        if knowledge.watch is not None:
            print(f"[boot] notes: watching {knowledge.watch[1]} for new notes and docs "
                  f"({st_['watched']} there now; checks every {watch['seconds']:g}s, read-only)")
        if sem_line:
            print(f"[boot] notes: {sem_line}")
        if knowledge.semantic is not None and not knowledge.semantic.enabled:
            knowledge.semantic.wait_for_ollama()      # Ollama not up yet: switch on if it shows up soon
    toolbox = ToolBox(cfg.get("tools", {}), knowledge=knowledge, memory=memory, data_dir=DATA)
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
        print(f"[boot] memory: {known} fact{'s' if known != 1 else ''} about you (facts.md in her data folder)"
              + (f", over the {facts.max_facts} limit, so only the first {facts.max_facts} are used"
                 if known > facts.max_facts else ""))
    from stella.gpucheck import resolve_brain
    from stella.config import read_local
    from stella.models import startup_model
    # config.local.yaml's llm.model wins, then his pick on the page (settings.json), then config.yaml
    cfg["llm"]["model"], model_from = startup_model(cfg, DATA, read_local(args.config))
    if model_from != "config.yaml":
        print(f"[boot] brain: {cfg['llm']['model']} (from {model_from})")
    if str(cfg["llm"].get("model") or "auto").lower() == "auto":   # pick the brain that fits this GPU
        cfg["llm"]["model"] = resolve_brain(cfg["llm"])
        print(f"[boot] brain: llm.model is auto, so {cfg['llm']['model']} (fits this graphics card)")
    print(f"[boot] connecting brain -> {cfg['llm'].get('model')} @ {cfg['llm'].get('base_url')}")
    brain = Brain(cfg["llm"], cfg["assistant"], tools=toolbox)
    brain.extra_prompt = voice_prompt(planned_tags(cfg["tts"]))   # can her voice laugh or sigh?
    brain.facts = facts                                             # what he asked her to remember
    resume_hours = float(mcfg.get("resume_hours", 6) or 0)
    chats = None
    if mcfg.get("chats", True):
        # Her chats (the sidebar on her page): the last one reopens if it was used within resume_hours.
        from stella.chats import ChatSession, ChatStore
        chats = ChatSession(ChatStore(DATA / "chats"), brain, name=name)
        if chats.resume(resume_hours):
            chat = chats.current()
            print(f"[boot] memory: picking up where you left off in \"{chat['title']}\" "
                  f"({len(brain.history) // 2} recent exchanges)")
        elif log is not None and resume_hours > 0 and not len(chats.store):
            # First run with chats: what she'd have resumed from the old log becomes her first chat.
            chats.adopt(log.recent(int(cfg["llm"].get("history_turns", 12)) // 2, resume_hours))
            if brain.history:
                print(f"[boot] memory: picking up where you left off ({len(brain.history) // 2} recent exchanges)")
    elif log is not None and resume_hours > 0:
        brain.history = log.recent(int(cfg["llm"].get("history_turns", 12)) // 2, resume_hours)
        if brain.history:
            print(f"[boot] memory: picking up where you left off ({len(brain.history) // 2} recent exchanges)")
    print("[boot] warming up brain (loads the model into VRAM)...")
    t0 = time.perf_counter()
    try:
        brain.warmup()
        print(f"[boot] brain ready in {time.perf_counter() - t0:.1f}s")
    except Exception as e:
        from stella.brain import explain_error
        line, hint = explain_error(e, getattr(brain, "model", ""))
        print(f"[boot] brain warmup failed: {line}")
        print(f"[boot] {hint}")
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

    # ---- web page: see her, type to her, tap to talk (http://127.0.0.1:8766)
    inbox: queue.Queue = queue.Queue()
    bus, web = None, None
    traycfg = cfg.get("tray", {}) or {}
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
                    "model": brain.model, "warm": brain.warm_state or "ready",
                    "theme": webcfg.get("theme", "eye"),
                    "voice": speaker.engine_name}

        web = WebServer(webcfg, bus, inbox, hello=hello, timers=countdowns, log=print, chats=chats,
                        engine_token=ENGINE_TOKEN)
        web.mode = "engine" if args.engine else "window" if open_how == "window" else "browser"
        from stella.attachments import Limits
        web.brain, web.data_dir, web.llm_cfg = brain, DATA, cfg["llm"]     # her page's model picker
        web.limits = Limits.from_config(cfg)                                # and attachments (hard limits)
        web.on_quit = lambda: quit_while_loading(speaker)   # until she's listening, then it's sign_off below
        try:
            web.start()
            print(f"[boot] web page: {web.url}")
            if web.phone_error:
                print(f"[boot] phone access: off ({web.phone_error})")
            elif web.phone_on:
                from stella.web import phone_addresses
                urls = phone_addresses(web.port)
                print("[boot] phone access: on (this PC, plus your Tailscale devices with the key; nothing else)")
                if urls:
                    print(f"[boot]   on your phone, with Tailscale on, open {' or '.join(urls[:2])}")
                else:
                    print(f"[boot]   on your phone, with Tailscale on, open http://<your PC's Tailscale name>:{web.port}"
                          " (the Tailscale app shows the name)")
                print("[boot]   new phone? pair it once with the link from: python scripts/phone_token.py --link")
        except OSError as e:
            print(f"[boot] web page couldn't start on port {web.port} ({e}). Change web.port in config.local.yaml.")
            bus, web = None, None

    # The tray icon's tooltip follows her state through the bus, so it needs one even with the page off.
    from stella import tray as traymod
    if bus is None and not args.ptt and traymod.wanted(traycfg, args.no_tray):
        from stella.web import Bus
        bus = Bus()

    watcher = None
    if knowledge.watch is not None:
        def learned(names: list[str]) -> None:
            status(f"[notes] learned {', '.join(names)} (from your {knowledge.watch[0]})")
            if bus is not None:
                bus.emit("learned", files=names)
        watcher = FolderWatcher(knowledge, seconds=watch["seconds"], on_new=learned)
        watcher.start()

    st = Stella(cfg, brain, speaker, bus=bus, log=log)
    st.data_dir = DATA            # where a model picked on her page is remembered, and attached files live
    st.console = not args.engine  # engine mode: nothing reads the console (her page and the mic still work)
    if chats is not None:
        chats.bus = bus
        st.chats = chats
    if web is not None:
        web.on_stop = lambda: st.interrupt("page")     # her page's Stop button: the same cut as talking over her
        web.busy = st.busy                             # her ping's busy flag (saving is added by the page itself)
    st.farewell = Farewell.from_config(cfg, memory, brain)   # "save tonight's chat?" when he says goodbye
    toolbox.set_announcer(st.announce)  # push-to-talk: speak right away (other modes queue it)
    if web is not None:
        LevelMeter(bus, read_in=lambda: float(getattr(st.mic, "level", 0.0)),
                   read_out=lambda: float(getattr(speaker, "level", 0.0))).start()

    stt = None
    if not args.text:
        from stella.stt import Transcriber

        print(f"[boot] loading Whisper '{cfg['stt'].get('model')}'...")
        stt = Transcriber(cfg["stt"])
        print(f"[boot] Whisper running on {stt.device} ({stt.compute_type})")
        tune_ears(stt, cfg)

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

    # ---- tray icon (Windows): open her page, mute the mic, show/hide the console, restart, quit.
    # Every button goes through the same queue as the web page, so the main loop does the work.
    tray = None
    if not args.ptt:   # push-to-talk waits on Enter in the console, so the icon couldn't reach it
        muting = {"to": False}

        def toggle_mute() -> None:
            muting["to"] = not muting["to"]
            if st.mic is not None and hasattr(st.mic, "muted"):
                st.mic.muted = muting["to"]      # right away, even mid-reply; the loop catches up after
            inbox.put(("mute", muting["to"]))

        def sign_off(reason: str) -> None:
            st.interrupt("tray")                 # mid-reply? she stops, then signs off
            inbox.put(("quit", reason))

            def force() -> None:                 # something's stuck: don't leave a ghost in the tray
                print(f"\n[tray] {name} didn't sign off within {QUIT_GRACE_SECONDS}s, so she's closing now.")
                if tray is not None:
                    tray.stop()
                os._exit(RESTART_CODE if reason == "restart" else 0)
            t = threading.Timer(QUIT_GRACE_SECONDS, force)
            t.daemon = True
            t.start()

        def open_page() -> None:
            # Her own window, like Stella.exe opens it (a browser tab with web.open_as: browser).
            shown = appwindow.open_page(web.url + "/", "browser" if open_how == "browser" else "window", DATA)
            if shown == "window" and web.mode == "browser":
                web.mode = "window"

        tray = traymod.start(traycfg, name=name, no_tray=args.no_tray,
                             open_page=open_page if web is not None else None,
                             toggle_mute=toggle_mute if hands_free else None, is_muted=lambda: st.muted,
                             restart=lambda: sign_off("restart"), quit=lambda: sign_off("quit"))
        if tray is not None:
            bus.watch(tray.on_event)
            tray.on_event({"type": "state", "state": bus.state})
        if web is not None:
            web.on_quit = lambda: sign_off("engine")   # /api/quit: the same clean exit as the tray's Quit

    try:
        run_session(st, args, cfg, name, web, webcfg, brain, speaker, stt, inbox, hands_free, open_how, DATA)
    except BaseException:
        if tray is not None:
            tray.stop(show_console=True)     # a hidden console mustn't hide what went wrong
        raise

    st.state("offline")
    if tray is not None:
        tray.stop()
    if watcher is not None:
        watcher.stop()
    if web is not None:
        time.sleep(0.3)  # let the page hear "offline"
        web.stop()
    if remote is not None:
        remote.stop()
    speaker.close()
    print(f"  ==== {name} offline ====")
    if st.exit_reason == "restart":
        print(f"  ==== {name} restarting ====")
        return RESTART_CODE
    return 0


def quit_while_loading(speaker, leave=os._exit) -> None:
    """/api/quit before she's ready. Her ears can take a minute to load and nothing reads the queue yet,
    so there's no goodbye to run: let a save finish, close the voice server she started, and go."""
    print("[web] closing before she finished loading")
    try:
        deadline = time.monotonic() + QUIT_GRACE_SECONDS
        while saving.active() and time.monotonic() < deadline:
            time.sleep(0.05)
        speaker.close()
    except Exception as e:  # noqa: BLE001  whatever it was, she still closes
        print(f"[web] couldn't close her voice: {e}")
    finally:
        leave(0)


def run_session(st, args, cfg, name, web, webcfg, brain, speaker, stt, inbox, hands_free,
                open_how: str = "browser", data=None) -> None:
    """Say hello, then talk until goodbye (or the tray icon's Quit or Restart)."""
    print(f"\n  ==== {name} online ====")
    print("  Say or type 'goodbye' to shut down. Ctrl+C to force quit." if st.console
          else "  Engine mode: say 'goodbye' or use the tray icon's Quit to shut down.")
    if web is not None:
        print(f"  Open {web.url} to see her and type to her.")
        if not args.engine and not args.no_browser and open_how != "none":
            from stella import appwindow

            def show() -> None:
                shown = appwindow.open_page(web.url + "/", open_how, data)
                if shown != "window" and web.mode == "window":
                    web.mode = "browser"       # no Edge or Chrome: she opened in a tab after all
            threading.Timer(0.3, show).start()
    user = str(cfg["assistant"].get("user_name", "") or "")
    if not user:
        print("  Tip: tell her your name. In config.local.yaml put:  assistant:  then  user_name: YourName")
    hello_line = pick_greeting(user, time.localtime().tm_hour, resumed=bool(brain.history))
    print(f"{CYAN}{name}:{RESET} {hello_line}")
    st.bus.emit("announce", text=hello_line)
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


def relaunch(argv: list[str]) -> int:
    """The tray icon's Restart, when she wasn't started by Stella.exe (which restarts her itself):
    start a fresh copy with the same options (no new browser tab: her page reconnects by itself)."""
    import subprocess

    args = list(argv) + ([] if "--no-browser" in argv else ["--no-browser"])
    cmd = [sys.executable, str(Path(__file__).resolve()), *args]
    if ENGINE_TOKEN:      # the new copy answers /api/quit with the same key
        os.environ["STELLA_ENGINE_TOKEN"] = ENGINE_TOKEN
    if os.name == "nt":   # a new console for the new copy (none in engine mode); this one closes
        flag = "CREATE_NO_WINDOW" if "--engine" in argv else "CREATE_NEW_CONSOLE"
        subprocess.Popen(cmd, cwd=str(ROOT), creationflags=getattr(subprocess, flag, 0))
        return 0
    os.execv(sys.executable, cmd)   # replaces this process (never returns)
    return 0


if __name__ == "__main__":
    code = main()
    if code == RESTART_CODE and not os.environ.get("STELLA_LAUNCHER"):
        code = relaunch(sys.argv[1:])
    sys.exit(code)
