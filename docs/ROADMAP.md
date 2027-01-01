# Stella Roadmap

## Phase 1: The talking loop ✅ (done)
- [x] Record from mic with automatic end-of-speech detection
- [x] Whisper speech-to-text on GPU, with CPU fallback
- [x] Local LLM brain over the OpenAI-compatible API (Ollama / KoboldCpp / LM Studio)
- [x] Kokoro voice, plus a zero-setup Windows fallback voice
- [x] Sentence streaming + overlapped synth/playback for low latency
- [x] Strip `<think>` reasoning and markdown so Stella never reads them aloud
- [x] Text mode for testing, setup checker, latency timings
- [x] Running on the laptop (RTX 4080): Whisper on CUDA, Qwen3 8B fully on GPU
- [x] Latency tuning: thinking off, cache-stable prompt, model warmup, IPv4 instead of localhost (82s -> 0.06s first word)
- [x] Fast start: begin speaking at the first comma or natural pause
- [x] Gapless playback through one open stream, with punctuation-based pauses
- [x] Type or talk in voice mode

## Phase 2: Feels alive ✅ (done)
- [x] Hands-free: always-on mic with a wake state machine
- [x] Name check wake: "Stella, ..." in one breath (Whisper), works with no training
- [x] openWakeWord support: drop in models/hey_stella.onnx and she switches automatically
- [x] Train the "Hey Stella" model (v1: recall 0.61 / 1.45 false wakes per hour on synthetic tests; real-voice testing next)
- [x] Silero VAD instead of energy detection (ignores fans, keyboard, music)
- [x] Conversation mode: keeps listening for a follow-up after answering
- [x] Wake and sleep chimes; she never hears herself while talking
- [x] Barge-in: start talking and Stella stops to listen (echo canceller, auto speakers/headphones detection, remembers only what she said, false-alarm pickup)
- [x] Thinking sound / more sound effects (soft pulse when a reply is slow, timer ding, "didn't catch that" blip)
- [x] Windows installer (Stella-Setup.exe): her own Python, Ollama and her brain, Start menu, start with Windows, uninstall that keeps your data if you want; updates herself on launch
- [x] Ideas from Kelpie (saykelpie.com): Whisper expects your names (her name, yours, stt.extra_words, your app shortcuts and installed apps), Whisper starts on what you said the moment you pause instead of after the full silence, and llm.model: auto picks the Qwen3 that fits the graphics card (installer too)
- [x] Run as a background app with a tray icon (open her page, mute the mic, show/hide the console, restart, quit; the tooltip shows her state)

## Phase 3: Tools (Stella actually does stuff) (in progress)
- [x] Tool-calling loop in the brain (Ollama native tools, multi-round)
- [x] Timers with spoken alerts, list and cancel (time and date were already in the prompt)
- [x] Alarms at a clock time ("wake me at 7:30", list and cancel, saved so they survive a restart, shown on her page)
- [x] Open apps (Start Menu, Store apps, desktop shortcuts, custom aliases) and websites, Google search
- [x] PC stats: CPU/RAM, GPU temp/usage/VRAM/power, disk, battery, uptime
- [x] Weather (Open-Meteo, no API key: now, tomorrow, a weekday, the week)
- [x] Media control: play/pause, next/previous, volume (media keys, works with Spotify and YouTube)
- [ ] Google Calendar
- [x] Web lookups: read pages and search, read-only and opt-out (Playwright, headless Chromium)

## Phase 4: Memory + personality
- [x] Conversation log she can search, and resuming after a restart
- [x] Save notes to the vault (ask / auto / off), only ever new notes in her own folder
- [x] How she talks: character bible (prompts/stella_examples.md), assistant-speak scrubbing, repetition notes, time-aware greetings, numbers spoken naturally, real laughs/sighs with Chatterbox Turbo
- [x] Long-term memory file of facts about the user (remember / forget / list, facts.md, capped, in her prompt)
- [x] Search and read personal notes (any number of Obsidian vaults or .md folders, read-only, BM25, live refresh)
- [x] Semantic search over notes (embeddings) on top of keyword search (local Ollama nomic-embed-text, auto/on/off, cached, background index, falls back to keywords)
- [x] End-of-session summaries: ask her to recap or save tonight's chat as a note (a break over memory.session_gap_hours starts a new sitting)
- [x] She offers the summary herself when you say goodbye after a long chat (memory.goodbye_offer_turns, 6 by default; auto mode just saves it)
- [ ] Tune the personality prompt; maybe fine-tune a model on Stella's style

## Phase 5: The flex
- [x] Her web page: live chat, type or tap to talk, tool and note chips, timers, wake word meter, and her text-drawn eye (blinks, darting looks, pupil follows voice, pull-back intro) plus ASCII and space black hole themes
- [x] Phone access over Tailscale: her page on your phone (type to her, read her replies), off by default, Tailscale devices only, paired once with a key
- [ ] Hub device: a screen + mic + speaker satellite (Pi 5 or similar) running her page and mic, with the brain and voice staying on the PC. A mic array with built-in echo cancelling and beamforming (ReSpeaker-style or a USB speakerphone) makes barge-in on speakers as clean as headphones
- [x] Clap detection (Iron Man 2 style): clap twice to wake her, opt-in (`wake.clap`), rejects single and triple claps, talking, typing and music beats, never listens while she talks
- [ ] Smart home control (Home Assistant / smart plugs)
- [x] Plug-and-play voices: Kokoro, Chatterbox (own venv, auto-started server), ElevenLabs, any OpenAI-style server; voice bake-off script
- [x] Custom voice tooling: record, prep and check a clip for Chatterbox to clone, or blend Kokoro voices (scripts/make_voice.py, tts.custom_voice)
- [ ] Pick and record Stella's final voice

## Phase 6: Her own chat app
- [x] Many chats, like Claude or ChatGPT: a sidebar grouped Today / Yesterday / Earlier, new, rename, delete (confirmed on the page), switch; each chat is its own file in chats/ in her data folder (atomic writes, damaged files skipped)
- [x] Switching swaps her memory to that chat (its last llm.history_turns exchanges); switches wait for her to finish a reply, so nothing gets mixed up; the last chat reopens after a restart within memory.resume_hours
- [x] Chats name themselves from your first message (no extra brain call); rename overrides
- [x] Search across every chat, jumping to the message that matched
- [x] Her replies as safe markdown (bold, italics, lists, code blocks with Copy, web links only), Copy on every message, Regenerate her last reply, Stop mid-reply
- [x] Works on the phone too: the sidebar becomes a slide-over drawer, and every new route sits behind the same phone key check
- [x] Fully offline page (no web fonts or CDNs)
- [x] Model picker (switch her brain from the page): installed models with fit badges and what each can do, pull commands to copy, switches wait for her to finish a reply, warming up shown, the pick sticks
- [x] File attachments (drop a file or picture into a chat): paperclip, drag and drop and paste, chips before sending, hard limits on her PC, files kept on the message and sent again by Regenerate
- [x] Installable phone app (PWA: home screen icon, full screen): manifest, icons, iOS tags, safe-area padding, a shell-only service worker
- [x] Desktop app window (her page in its own window instead of a browser tab): Edge or Chrome app mode with her own profile, remembers its size, the default on Windows (web.open_as), the tray icon opens it too, and opening her again shows the running copy
- [x] App standard (so a hub can run her): port 8766 (Pulsar keeps 8765), --engine and --no-update, GET /api/ping and key-protected POST /api/quit, data in %APPDATA%\Stella (copied once from data/, the old folder kept), module.json
