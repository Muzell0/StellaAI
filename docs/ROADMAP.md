# Stella Roadmap

## Phase 1: The talking loop ✅ (current)
- [x] Record from mic with automatic end-of-speech detection
- [x] Whisper speech-to-text on GPU, with CPU fallback
- [x] Local LLM brain over the OpenAI-compatible API (Ollama / KoboldCpp / LM Studio)
- [x] Kokoro voice, plus a zero-setup Windows fallback voice
- [x] Sentence streaming + overlapped synth/playback for low latency
- [x] Strip `<think>` reasoning and markdown so Stella never reads them aloud
- [x] Text mode for testing, setup checker, latency timings
- [ ] **Get it running on the laptop and tune mic/voice settings**

## Phase 2: Feels alive
- [ ] Wake word: "Hey Stella" (train a custom openWakeWord model) instead of pressing Enter
- [ ] Silero VAD instead of energy detection (ignores fans, keyboard, music)
- [ ] Barge-in: start talking and Stella stops to listen
- [ ] Startup/listening/thinking sound effects
- [ ] Run as a background app with a tray icon

## Phase 3: Tools (Stella actually does stuff)
- [ ] Tool-calling loop in the brain
- [ ] Time, date, timers, alarms
- [ ] Open apps and websites
- [ ] PC stats: CPU/GPU temps, usage, VRAM
- [ ] Weather
- [ ] Spotify / media control
- [ ] Google Calendar
- [ ] Web search (online mode, opt-in)

## Phase 4: Memory + personality
- [ ] Long-term memory file of facts about the user
- [ ] RAG over personal notes and documents
- [ ] Conversation summaries so Stella remembers past sessions
- [ ] Tune the personality prompt; maybe fine-tune a model on Stella's style

## Phase 5: The flex
- [ ] HUD visualizer (web page with an animated core that pulses when Stella talks)
- [ ] Phone access over Tailscale
- [ ] Clap detection (Iron Man 2 style)
- [ ] Smart home control (Home Assistant / smart plugs)
- [ ] Custom voice
