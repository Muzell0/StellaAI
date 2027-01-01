# Stella

**Download:** [Stella-Setup.exe](https://github.com/Muzell0/StellaAI/releases/download/latest/Stella-Setup.exe) (installer)

A personal AI assistant that runs **100% locally**. Say "Hey Stella," talk, and she answers out loud. No cloud, no subscriptions, nothing leaves your machine (unless you choose a cloud voice).

```
 "Hey Stella" ──► Whisper (speech-to-text) ──► Local LLM (the brain) ──► Kokoro / Chatterbox (voice) ──► Stella speaks
                                               │
                              streams sentence by sentence, so Stella
                              starts talking before she's done thinking
```

> **Status:** She listens hands-free with her own "Hey Stella" wake word, answers out loud, and you can talk over her (barge-in). She uses tools (timers, alarms, apps, sites, web lookups, weather, PC stats, media, your Pulsar music player), remembers your conversations and facts about you, searches your notes and can save new ones, and has her own chat app in your browser (separate chats, search, formatted replies) and an icon by the clock. Her voice is swappable (Kokoro, Chatterbox, ElevenLabs, or one that's hers). She installs with a normal Windows setup and updates herself. You can open her page on your phone over Tailscale. Next up: Google Calendar. See [docs/ROADMAP.md](docs/ROADMAP.md).

## How it's built

| Part | What it does | Tech |
|---|---|---|
| Wake word | Knows when you're talking to her | [openWakeWord](https://github.com/dscripka/openWakeWord) "Hey Stella" model, or a Whisper name check |
| Ears | Hears speech (not your keyboard or fan), knows when you stopped | [Silero VAD](https://github.com/snakers4/silero-vad) |
| Speech-to-text | Turns audio into text | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) on the GPU |
| Brain | Decides what to say | Any OpenAI-compatible local server: [Ollama](https://ollama.com), KoboldCpp, LM Studio |
| Voice | Turns text into speech | [Kokoro](https://github.com/hexgrad/kokoro) by default (fast, clean); [Chatterbox](https://github.com/resemble-ai/chatterbox) for a more human voice that can laugh and sigh; ElevenLabs or any OpenAI-style voice server. See [docs/VOICES.md](docs/VOICES.md) |
| Hands | Does things: timers, alarms, apps, sites, PC stats, media | Tool calling (Ollama, or KoboldCpp / LM Studio when the server takes tools; if it refuses, she carries on without them) + small Python tools in `stella/tools/` |
| Memory | Remembers your chats and facts about you, searches your notes, saves new ones | A private conversation log and facts file, plus any Obsidian vault or `.md` folders you connect |
| Her page | See and type to her, timers and alarms, her eyes | A local web page (`http://127.0.0.1:8766`) in her own app window, no extra installs |
| Tray icon | Runs her in the background: open her page, mute the mic, restart, quit | [pystray](https://github.com/moses-palmer/pystray) (Windows) |

The latency trick: the brain streams its reply token by token, the reply gets cut into sentences, and each sentence goes to the voice the moment it's finished. While sentence one is playing, sentence two is already being synthesized. So Stella starts talking about as fast as the first sentence is generated.

## Install

Download `Stella-Setup.exe` from the link at the top (the **Latest build** release) and run it. It's a normal Windows setup:

- pick the folder (default `%LOCALAPPDATA%\Programs\Stella`, no admin needed),
- choose whether to install Ollama and download her brain (on by default): the Qwen3 that fits your graphics card, qwen3:14b on 16 GB cards and up, qwen3:8b on 10 to 12 GB (about 5 GB), qwen3:4b on smaller ones, whether to put a shortcut on the desktop, and whether to start Stella with Windows (minimized and listening, off by default),
- it downloads Stella from GitHub (Git is installed for you if it's missing), sets up a Python just for Stella, and installs her packages (PyTorch with CUDA on an Nvidia PC, her voice and ears, her hidden browser),
- it adds Stella to the Start menu and to Settings > Apps, and offers to open her when it's done.

All in, it's about 10 GB and can take 20 minutes or more, most of it downloads. Her ears and voice download their models (about 1 GB) the first time she starts.

Windows may say **"Windows protected your PC"** because the setup isn't signed: click **More info**, then **Run anyway**.

Delete the setup file afterwards. Stella updates herself from GitHub every time she opens, and running the setup again repairs an install.

**Uninstall:** Settings > Apps > Stella > Uninstall. It asks whether to delete her saved data (her memory of your chats, the facts she knows about you, your alarms and settings). Say No and they wait in `%APPDATA%\Stella\kept`, then come back if you install her again. Ollama is its own app: uninstall it separately if you want it gone too.

Build the setup: `powershell -ExecutionPolicy Bypass -File installer\build.ps1` (needs Inno Setup 6). It lands in `dist\`. Try it in a throwaway folder (install, again on top, uninstall, reinstall, uninstall) with `powershell -ExecutionPolicy Bypass -File installer\test-setup.ps1`; it won't run on a PC that already has Stella installed.
GitHub Actions builds and tests it whenever `installer/` changes, and replaces the **Latest build** release when that lands on `main` (or by hand from the Actions tab). Code changes don't need a new setup: it always downloads the newest code.

## Manual setup (for working on Stella)

Built and tuned for an RTX 4080 Laptop (12GB VRAM). Works on any Nvidia GPU with 8GB+, or even CPU (slower). This is the long way round, for a copy you change yourself; `python main.py` in it never updates itself.

### 1. Install the basics

- **Python 3.11** from [python.org](https://www.python.org/downloads/). Check **"Add python.exe to PATH"** during install. (3.10 to 3.12 work; Kokoro doesn't support 3.13 yet.)
- **Git** from [git-scm.com](https://git-scm.com/download/win)
- **Ollama** from [ollama.com](https://ollama.com/download)

### 2. Clone and make a virtual environment

Open PowerShell:

```powershell
git clone https://github.com/Muzell0/StellaAI.git
cd StellaAI
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activate script, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

You'll see `(.venv)` at the start of your prompt when it's active. Activate it every time you open a new terminal to work on Stella.

### 3. Install PyTorch with CUDA (do this BEFORE requirements)

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

This is the GPU version. If you skip it, pip installs the CPU-only version and everything runs slower.

### 4. Install everything else

```powershell
pip install -r requirements.txt
```

For web browsing (reading pages and looking things up for you), also download her hidden browser once:

```powershell
python -m playwright install chromium
```

### 5. Download the brain

```powershell
ollama pull qwen3:8b
```

About 5GB. Qwen3 is good at following instructions and at tool calling, which matters a lot in Phase 3.

### 6. Run the setup check

```powershell
python scripts/check_setup.py --speak
```

This checks your Python version, GPU, mic/speakers, and LLM connection, then says a test line out loud. The first run downloads the Kokoro voice model (~300MB), so give it a minute. Fix anything marked `[FAIL]` before moving on.

### 7. Talk to Stella

Test the brain and voice by typing first:

```powershell
python main.py --text
```

Then the real thing, hands-free:

```powershell
python main.py
```

- **Wake her up:** say **"Stella, what time is it?"** in one breath, or just **"Hey Stella"**, wait for the chime, then talk. With clap wake on (below), **clap twice** instead.
- **Keep talking:** after she answers, she listens for a few more seconds, so you can reply without saying her name again. If you stay quiet, a soft chime means she went back to waiting. If a reply takes a moment, a quiet pulse plays until she starts talking, a timer or alarm rings a little bell before she tells you, and a soft low blip means she didn't catch what you said.
- **Her page:** when she boots, **http://127.0.0.1:8766** opens in her own window (on Windows: Edge's or Chrome's app mode, so no address bar or tabs, and it remembers its size; elsewhere, a browser tab). It shows what she hears and says, the notes and tools she used, your timers and alarms, and her eyes, drawn entirely in text characters: purple, half-lidded and smirking while she waits (with the occasional eye roll), attentive while she listens, glancing around while she thinks, brows bouncing while she talks, and shut when she's offline. Press **T** to switch looks (eye, ASCII black hole, or the full-color space version). Type to her there any time, or hit the mic button (or **Ctrl+Space**) instead of saying her name, and tap it again when you're done to send right away. Prefer a normal browser tab? `web.open_as: browser` in `config.local.yaml` (or `--browser` once); `open_as: none` opens nothing on boot, and `--no-browser` skips it once. Don't want the page at all? `python main.py --no-web`.
- **Her chats (like Claude or ChatGPT):** her page keeps separate conversations in a sidebar, grouped Today, Yesterday and Earlier. **New** starts a fresh chat (she forgets the last one until you go back to it), clicking a chat reopens it right where you left off (she remembers its last `llm.history_turns` exchanges), and the pencil and bin icons rename or delete one (delete asks first, on the page). What you say out loud and what you type both land in the open chat, and each new chat names itself from your first message. **Search** (or **Ctrl+K**) looks through every chat and jumps to the message that matched. Her replies show proper formatting (bold, lists, code blocks with a **Copy** button, links), every message has **Copy**, her last reply has **Regenerate** (asks again and replaces it), and **Stop** (or **Esc**) cuts her off mid-reply, the same as talking over her. Restart within `memory.resume_hours` and the chat you had open comes back. On a narrow window or your phone the sidebar slides in from the menu button. Chats are saved in `chats` in her data folder (one file each, never pushed); `memory.chats: false` turns them off and brings back the old single running log. Switching chats while she's still answering waits for her to finish (or press Stop), so a reply always lands in the chat it started in.
- **Pick her brain:** the button at the top of her chat shows the model she's using and whether it fits your graphics card (**fits**, **tight** or **too big**). Click it for every chat model Ollama has, with its size and what it can do (an eye: sees pictures; a wrench: uses her tools; a bulb: can think first), and click one to switch. The switch waits until she finishes a reply, the button says **warming up** while the new model loads, and your pick sticks after a restart (unless `llm.model` is set in `config.local.yaml`, which always wins). The list also suggests models worth downloading, each with its exact `ollama pull` command and a **Copy** button: run it yourself in a terminal, then open the list again. She never downloads anything herself. If Ollama isn't running, the list says so.
- **Attach files:** the paperclip (or drag files onto the chat, or paste a picture) attaches text and code files, Word (.docx), PDF (needs `pip install pypdf`), web pages and pictures (PNG, JPEG, GIF, WebP). They show as chips above the box with their size and a thumbnail; the **x** takes one off before you send. Programs, scripts Windows would run and archives are refused with a plain reason, and so is anything over 20 MB or past 5 files a message (`attachments:` in config.yaml). She reads what's inside, but never runs or opens anything. Pictures need a model that can see: if hers can't, the chip says which installed model can (switch to it in the picker), or which one to pull. The files stay on that message in the chat (pictures show there, anything else downloads when you click it), and **Regenerate** sends them again. Copies are kept in `attachments` in her data folder (never pushed). Voice turns never carry files. Details: [docs/MODELS_AND_FILES.md](docs/MODELS_AND_FILES.md).
- **Type instead:** type on her page, or in the terminal window and press Enter.
- **Shut down:** say or type **"goodbye Stella"**, or pick **Quit** on her tray icon. After a long chat, "goodbye" first asks whether to save it to your vault as a note; say yes, or just stay quiet (or say goodbye again) and she signs off. Quit on the tray icon skips the question, and Ctrl+C always quits right away.
- **Tray icon (Windows):** while she runs, her icon sits by the clock, and hovering over it shows what she's doing (waiting, listening, thinking, talking, muted). Right-click it to:
  - **Open her page**: her own window again (double-clicking the icon does this too)
  - **Mute mic**: she stops listening for her name and can't be talked over, until you click it again. Typing still works, and so does the mic button on her page (that's you asking on purpose). Her page says "Mic muted" meanwhile.
  - **Show console / Hide console**: her console window, so she can run in the background with nothing on the taskbar. To hide it every time she starts, set `tray.hide_console: true`.
  - **Restart**: she signs off and starts fresh (opened from Stella.exe, she checks for updates on the way back up; her page reconnects by itself)
  - **Quit**: the same sign-off as "goodbye"

  No icon this time: `python main.py --no-tray`. Never: `tray.enabled: false`. It needs `pystray` and `Pillow` (both in requirements.txt, so the setup and her updates install them); if they're missing she says so at boot and runs without the icon.

Out of the box she uses the **name check** (Whisper listens for her name). For a proper Alexa-style wake word, train "Hey Stella" with [docs/WAKE_WORD.md](docs/WAKE_WORD.md) and drop the file in `models/`. She switches over automatically.

Prefer pressing a key? `python main.py --ptt` is the old press-Enter-to-talk mode.

**Clap to wake her (optional, Iron Man 2 style):** set `wake.clap: true` in `config.local.yaml`, then **clap twice** (about 0.15 to 0.8 s apart) and wait for the chime, just like "Hey Stella". The boot log says `[boot] clap wake: on` when it's working. One clap, three or more claps, talking, typing and music don't count, and she never listens for claps while she's talking or making any sound. It errs on the side of missing a clap rather than waking for nothing, so if the room is loud (music playing) she ignores claps until it quiets down. Tuning:
- She misses your claps: `wake.clap_sensitivity: high` (or a number up to `1`), or clap a bit louder and closer to the mic.
- She wakes on her own: `wake.clap_sensitivity: low` (or a number down to `0`).
- Want to see what she hears? `wake.show_claps: true` prints every sharp sound with its numbers and whether it counted (for example `too bassy` for a desk knock, `three or more claps: not a wake`).

**Keychain remote (optional):** a one-button ESP32 remote on your Wi-Fi can wake her (click), hold-to-talk, or make her stop (double-click). It's off by default, needs a token you make with `python scripts/remote_token.py`, and only answers your home network. Parts, wiring, sketch, and setup: [hardware/esp32_remote/README.md](hardware/esp32_remote/README.md).

### Her page on your phone (Tailscale)

Open her page on your phone, anywhere, and type to her and read her replies. It goes over
[Tailscale](https://tailscale.com) (a free private network between your own devices), so nothing is opened
to the internet. It's off by default.

1. Install Tailscale on the PC and your phone and sign in to the same account on both.
2. On the PC, make a key: `python scripts/phone_token.py`. Paste the two lines it prints into `config.local.yaml`:

   ```yaml
   web:
     phone_access: true
     phone_token: <the key it printed>
   ```

3. Restart her. The boot lines show the address to open, like `http://your-pc:8766`. If Windows asks whether
   Python may use networks, allow it.
4. Pair the phone once: run `python scripts/phone_token.py --link` and open that link on the phone (send it
   to yourself privately, then delete the message). It signs the phone in and takes the key out of the
   address bar. After that, just open `http://your-pc:8766` (add it to your home screen).

What it does and doesn't allow:

- This PC keeps working with no key, same as always.
- Only devices on your Tailscale network get in, and only after pairing. Your Wi-Fi, the internet and
  proxies (`tailscale serve`/`funnel`, don't use them for this) are refused even with the key, and each
  refused address is logged once. The key itself is never logged.
- The phone can type and read, but the mic button is hidden there: her mic is on the PC.
- Lost a phone, or want everyone signed out? Make a new key with `python scripts/phone_token.py`, put it
  in `config.local.yaml`, restart her and pair again.
- Page won't load on the phone? Check Tailscale is on on both, try the other address from the boot lines,
  and check Windows Firewall lets Python accept connections on the network Tailscale uses.
- The paperclip works on the phone too: it offers your photo library, the camera and your files.

**Add her to your home screen** (she opens full screen, with her own icon, like an app):

- **iPhone (Safari):** open her page, tap **Share**, then **Add to Home Screen**. The first time you open
  her from the home screen she may ask you to pair again, because home screen apps on iPhone keep their own
  sign-ins apart from Safari: paste the key (the part after `key=` in the pairing link) into the box on that
  page and tap **Pair**. Once.
- **Android (Chrome):** open her page, tap the **three dots**, then **Add to Home screen** (or **Install app**).

Over plain `http` on Tailscale, the home screen icon opens her page full screen, which is all she needs.
Browsers keep a few app features for `https` pages only, so the small offline helper (a service worker that
keeps a copy of her page so it opens instantly) only runs on her own PC at `127.0.0.1`. It never keeps
anything live: her replies, your chats and the event stream always come straight from her.

### Things she can do

| Say something like | Tool |
|---|---|
| "Set a timer for ten minutes" / "set a pizza timer for 12 minutes" | timers (she speaks up when it's done) |
| "How long's left on my timer?" / "cancel the pizza timer" | timers |
| "Wake me at 7:30" / "set an alarm for 6 pm tomorrow" / "set a gym alarm for Friday at 6 am" | alarms (she speaks up at that time) |
| "What alarms do I have?" / "cancel my 7:30 alarm" | alarms |
| "Open Discord" / "open Roblox Studio" | open apps (anything in your Start Menu) |
| "Open YouTube" / "look up RTX 4080 laptop temps" | open websites, Google search |
| "What's on theverge.com right now?" / "read me the top post on news.ycombinator.com" | read a web page herself (hidden, read-only) |
| "Look up Kokoro TTS and tell me what it is" / "find reviews of the Xbox Elite controller" | web lookup: she searches, reads the results and answers |
| "Take a screenshot of github.com/Muzell0" | page screenshot, saved in `screenshots` in her data folder |
| "How's my PC doing?" / "how hot is my GPU?" | PC stats |
| "Pause the music" / "next song" / "turn it down a bit" | media keys and volume |
| "Play Blinding Lights" / "put on something chill" / "what's playing?" / "skip this" | Pulsar, your music player (once you turn it on, below) |
| "What did I save about Roblox prompting?" / "what's in my studio brief?" | your notes (once you connect them, below) |
| "What's the newest thing in my drop folder?" / "what did my lab report say about gravity?" | documents you dropped in your watch folder (below) |
| "What did I say about the NAS last week?" / "remember when we talked about leg day?" | past conversations |
| "What did we cover tonight?" / "save tonight's chat as a note" / "recap today" | reads back this sitting (or today) from her log, then sums it up or saves it as a note (after a long chat she also offers this when you say goodbye) |
| "Remember that I lift on Mondays" / "what do you know about me?" / "forget the thing about Mondays" | facts about you |
| "Save that to my vault" / (or she offers: "want me to save that?") | new note in your vault's `Stella/` folder |
| "What's the weather?" / "will it rain tomorrow in Philly?" / "what's the weather this week?" | weather (Open-Meteo, no API key needed) |

Web browsing is read-only on purpose: she only loads pages (plain GET requests), never sends forms, signs in,
buys or downloads anything, closes pop-ups, and won't open pages on your PC or home network. Each page has a
time limit and she opens at most 3 pages per request. She reads pages by their address, not the tab you have
open. Settings are under `tools.browse` in `config.yaml`; remove `browse` from `tools.groups` to turn it off.

Weather is the one other online lookup besides browsing: she asks [Open-Meteo](https://open-meteo.com) (free,
no account or API key) and sends only the place name, or your coordinates. Set your home city once in
`config.local.yaml` (`tools.weather.location: Chicago`, or `"Springfield, IL"`, or `"39.78, -89.65"`) so
"what's the weather?" works without naming a place; with none set she asks you which city. Temperatures are in
Fahrenheit (wind in mph) by default; set `tools.weather.units: celsius` for Celsius and km/h. Remove `weather`
from `tools.groups` to turn it off.

### Pulsar (your music player)

If you run [Pulsar](https://github.com/Muzell0/Pulsar), she can drive it: play a song, artist, or vibe ("play something chill, and keep it going"), queue something next, pause, skip, go back, set Pulsar's volume, look songs up without playing them, and tell you what's on. Turn it on in `config.local.yaml`:

```yaml
tools:
  pulsar:
    enabled: true
    url: http://127.0.0.1:8765   # host and port from pulsar.toml
```

Pulsar keeps port 8765 and her page has its own, 8766, so both run on one PC as they are. (If you ever set them to the same port, the boot log says so.)

The boot log says `[boot] music: connected to Pulsar 0.9.8 ...` (or that it isn't running yet; she'll reach it once it is). Songs play on the Pulsar tab you opened last. Pulsar on another PC with a token set? Put `PULSAR_TOKEN=...` in `.env`, never in a config file.

### Talking over her (barge-in)

Start talking while she's mid-sentence and she stops, mid-word, to listen. Like a smart speaker, she knows
exactly what she's playing, so an echo canceller (WebRTC's AEC3, the one Chrome and Meet use, via
`pip install livekit`) subtracts her own voice from the mic. There's no speakers/headphones switch: she
measures how much of her voice reaches the mic and works it out herself within a second or two of talking.

| Setup | What to expect |
|---|---|
| Headphones / earbuds | Cuts in about a quarter second after you start. |
| Laptop or desk speakers | Usually under half a second. If you start right in the middle of a long sentence, she may finish that breath first (the canceller muffles overlapping speech when it isn't sure what's echo). Saying her name always works. |
| Speakers without `livekit` installed | Only her name cuts in, since the raw mic is full of her own voice. |

- **What she remembers:** only what she actually got out loud. If you cut her off halfway, she doesn't think she said the rest.
- **"Stop" / "okay okay" / "never mind":** she just goes quiet and listens. No reply to "stop".
- **False alarms:** if what "you said" turns out to be her own voice coming back (or nothing), she picks back up from the start of the sentence she was in, and gets a little harder to interrupt for the rest of the session.
- **Turn it off:** `wake.barge_in: off` in `config.local.yaml`.

### Memory

**She remembers your conversations.** Every exchange is written to `conversations/` in her data folder (a readable `.md` transcript per day). That folder is gitignored, so it stays on your computer. She can search it when you bring up something from before, and if you restart her within a few hours (`memory.resume_hours`), she picks up right where you left off.

**She remembers facts about you.** Say "remember that I lift on Mondays" and it becomes one line in `facts.md` in her data folder. Everything in that file goes into her prompt, so from then on she just knows it, no searching. Ask "what do you know about me?" to hear the list, or "forget the thing about Mondays" to drop one; if a fact changes ("I lift on Tuesdays now"), she swaps the old one out. It's a plain list, so you can edit it by hand too (she picks up changes on her next reply). It's capped at `memory.max_facts` (40) so it never crowds out the conversation, and like the rest of `data/` it never leaves your computer. Don't want it? `memory.facts: false`.

**Alarms survive a restart.** "Wake me at 7:30" saves the alarm to `alarms.json` in her data folder, so it's still set if you restart her. If one came due while she was closed, the boot log tells you she missed it. Alarms (and timers) only go off while Stella is running.

**She can save things to your vault.** When you say something worth keeping that's bigger than one fact (a decision, a plan, an idea), she can turn it into a tidy note. How much say you get is `memory.vault_saves`:

| Mode | What happens |
|---|---|
| `ask` (default) | She offers ("want me to save that?") and saves only if you say yes. The yes is checked in code, and an offer only counts for your very next message. If *you* asked her to save it, she just does. |
| `auto` | She decides on her own and tells you she saved it. |
| `off` | She never writes to your vault. |

**She offers to save tonight's chat when you say goodbye.** If you've talked for a while (at least `memory.goodbye_offer_turns` exchanges this sitting, 6 by default) and nothing from this sitting went to your vault yet, "goodbye Stella" gets one question first: "Before I go, want me to save tonight's chat to your vault?" Answer out loud or by typing, the same as any reply. On a yes she writes the chat up as a short note (decisions, plans, ideas, follow ups), saves it, tells you the title, then signs off. A no, anything unclear, silence for `memory.goodbye_answer_seconds` (10), or a second "goodbye" and she just signs off. In `auto` mode she skips the question and saves it. If her brain or the save fails, she says so and shuts down anyway (the chat is still in her log). `memory.goodbye_offer_turns: 0` turns the offer off.

Notes go in one folder, `memory.vault_folder` (default `Stella/`, inside your first knowledge source), with a `Stella.md` hub note listing everything she's saved. She only ever creates new files there. She can't touch anything else in your vault, and she never overwrites even her own notes.

### Connect your notes (Obsidian vault, or any folder of .md files)

Stella can search and read your own notes, so she can answer from what *you* saved. She never edits, moves, or deletes any of your notes. The only thing she can ever write is a *new* note inside her own `Stella/` folder (see Memory below), and you can turn that off.

1. Copy `config.local.example.yaml` to **`config.local.yaml`** (same folder as `config.yaml`).
2. Point it at your folders:

```yaml
knowledge:
  sources:
    - name: My Vault
      path: C:\Users\you\Documents\Obsidian\My Vault
    - name: School Notes          # as many as you want
      path: D:\School\notes
```

3. Restart Stella. The boot log says `[boot] notes: My Vault (673 notes; saves to Stella/, asks first)`.

`config.local.yaml` is gitignored, so your paths (and anything else personal you put there) never get pushed. Any setting from `config.yaml` can be overridden in it. New or edited notes are picked up automatically, no restart needed. The `.obsidian` and `.trash` folders are skipped. On her page, the notes she used show up as orange chips under her answer; click one to open it in Obsidian.

### Meaning search (find notes by what they mean, not just their words)

Keyword search finds a note when you use its words. Meaning search also finds it when you say it differently: "how do I look after my car?" finds your note about rotating tires. It runs fully on your PC through Ollama, and it turns on by itself once Ollama has the small embedding model:

```
ollama pull nomic-embed-text
```

Then restart Stella. The boot log says `[boot] notes: meaning search on (nomic-embed-text in Ollama; ...)`, and a moment later `[notes] meaning search ready: 1,234 sections (...)`. Without the model, the boot log has one line telling you the command above, and search is keyword only, just like before. Stella never downloads or installs anything for you.

- **How it ranks:** both searches run, and their rankings are merged (reciprocal rank fusion), so a note that matches your words *and* your meaning comes first.
- **Fast after the first time:** the index builds in the background (boot never waits), and every section's embedding is cached in `embeddings/` in her data folder (never pushed), keyed by its text and the model. Restarts and edits only embed what's new or changed, including files dropped in the watch folder.
- **Never in the way:** if Ollama is closed, slow, or answers with junk, that search quietly uses keywords only, and the console says so once.
- **Settings** (in `config.local.yaml`): `knowledge.semantic` is `auto` (default: on if the model is there), `on` (same, but tells you loudly at boot if the model is missing), or `off`. `knowledge.embed_model` picks the model (default `nomic-embed-text`), and `knowledge.semantic_min_score` (0.5) is how alike a section must be to count.

### Watch folder (drop files in, she learns them)

Set one folder where you can drop notes and documents, and she picks them up by herself, no restart:

```yaml
knowledge:
  watch_folder: C:\Users\you\Documents\Stella Inbox
```

- **What she reads:** `.md`, `.txt`, `.docx` (Word), `.html`, and `.pdf` if you `pip install pypdf` (optional). Subfolders count. Files over 10 MB, Word's `~$` lock files, and downloads still in progress are skipped.
- **How fast:** she checks every `knowledge.watch_seconds` (10). A file counts once it has stopped changing between two checks, so a big copy isn't read half-done. The console says `[notes] learned Lab report.docx`.
- **Read-only:** she never edits, moves, or deletes anything there, and her own vault saves never go there.
- Ask "what did I drop in lately?" and she lists the newest files; everything in it is searchable like your notes.

### Where her data lives

Her chats, conversation log, facts, alarms, your model pick (`settings.json`), attached files, the meaning search cache, screenshots and logs all live in **her data folder**:

- **Windows:** `%APPDATA%\Stella` (paste that into File Explorer's address bar). Never in the app folder, so updates, going back a version and uninstalling can't touch it.
- **Linux and macOS:** the repo's `data/` folder, as before.
- **Anywhere:** set `STELLA_DATA_DIR` to use another folder (the tests do this).

The first time she starts on Windows after this change, she **copies** the old `data\` folder into `%APPDATA%\Stella` and says so in one boot line. The old folder is left exactly as it was, as a backup: once you've checked everything came over, you can delete it yourself. The copy goes to a temporary folder first and is renamed into place, so a copy that gets cut off (a crash, the PC sleeping) is simply done again next time. If you run two copies of her on one PC (say the installed one and a dev folder), they share this one folder; the first one opened brings its data over, and the other's old folder is left alone (its boot line says so). Your settings files (`config.local.yaml`, `.env`, `prompts/about_me.md`, voice clips) stay where they are.

### Started by a hub (engine mode)

Stella works on her own, exactly as above. She also follows a small standard so a hub app on this PC can install, start, check and stop her; she never looks for one, waits for one or reads its files. It's all in `module.json` and `stella/standard.py`:

- `python main.py --engine` starts her with no window and no console input (her page, the mic and the tray icon still work). What she prints also goes to `logs\stella.log` in her data folder. `--no-update` tells `launch.py` not to pull new code first (she still updates the usual way when you open her yourself).
- `GET http://127.0.0.1:8766/api/ping` answers at once: `{"app": "stella", "version": "...", "mode": "engine" | "window" | "browser", "busy": false}`. `busy` is true while she's replying, talking or saving.
- `POST /api/quit` closes her cleanly (saving everything, no spoken goodbye), but only from this PC and only with the key from the `STELLA_ENGINE_TOKEN` environment variable in the `X-Stella-Engine` header. Without that variable it always answers 403. The key is never logged or passed on to anything she starts.
- Opening her (Stella.exe, the Start menu) while a copy is already running shows that copy instead of starting a second one.

## Configuration

Picking her model on the page, and attaching files to a message: [docs/MODELS_AND_FILES.md](docs/MODELS_AND_FILES.md).

Everything lives in [`config.yaml`](config.yaml). The ones you'll actually touch:

| Setting | What it does |
|---|---|
| `llm.model` | Which model the brain uses. Anything you've pulled in Ollama. |
| `llm.base_url` | Swap servers. Using KoboldCpp instead? Set `http://127.0.0.1:5001/v1`. |
| `stt.model` | Whisper size. `small.en` is the sweet spot. `base.en` is faster, `medium.en` is more accurate. |
| `tts.kokoro.voice` | Stella's voice. See below. |
| `audio.input_device` | Which mic. `check_setup.py` lists the numbers. |
| `audio.silence_seconds` | How long you can pause before Stella thinks you're done. Raise it if she cuts you off. |
| `wake.mode` | `auto` (wake word model if you have one, else name check), `oww`, `name`, or `off` (press Enter). |
| `wake.threshold` | Wake word sensitivity. Lower if she misses you, higher if she wakes up randomly. |
| `wake.follow_up_seconds` | How long she keeps listening after answering, so you can reply without her name. |
| `wake.sounds` | Turn the chimes on or off (this also turns off the thinking sound and the "didn't catch that" blip). |
| `wake.clap` | Clap twice to wake her (`false` by default). `wake.clap_sensitivity` is `low`, `medium` or `high`, or 0 (strictest) to 1 (easiest). `wake.clap_gap_seconds` is how far apart the two claps can be (`[0.15, 0.8]`), `wake.clap_cooldown_seconds` how long claps are ignored after a clap wake, and `wake.show_claps: true` prints what the clap detector hears. |
| `wake.thinking_sound` | A quiet pulse if her first word takes longer than `wake.thinking_delay_seconds` (0.8 by default); it fades out the moment she starts talking. Volume is `wake.thinking_volume`. Voice modes only, never in `--text`. |
| `tools.groups` | Which tool groups are on: `timers` (timers, alarms and the clock), `apps`, `system`, `media`. |
| `tools.apps` | Your own app shortcuts, like `my notes: C:\Users\you\notes.txt`. |
| `knowledge.sources` | Folders of notes she can search (put these in `config.local.yaml`). |
| `knowledge.semantic` | Meaning search over your notes: `auto` (on if Ollama has `nomic-embed-text`), `on`, or `off`. |
| `web.port` | Her page's port: 8766 (Pulsar keeps 8765). Set it in `config.local.yaml` to move her. |
| `web.open_as` | How her page opens on boot: `window` (her own app window, the Windows default), `browser` (a tab, the default elsewhere) or `none`. `--window`, `--browser` and `--no-browser` pick once. |
| `memory.chats` | Separate chats on her page (sidebar, search, rename, delete), saved in `chats` in her data folder. On by default. |
| `tray.enabled` | Her icon by the clock: `auto` (on for Windows, off elsewhere), `true` or `false`. `--no-tray` skips it for one run. |
| `tray.hide_console` | `true` hides her console window once the icon is up (the icon's menu brings it back). Off by default. |

**Your own settings go in `config.local.yaml`** (gitignored). It only needs the lines you want to change; everything else comes from `config.yaml`. Start from `config.local.example.yaml`.

### Pronunciation

If she says a word wrong (your name, a brand, a server name), add it to `tts.pronounce` in `config.local.yaml`:

```yaml
tts:
  pronounce:
    Siobhan: /ʃɪvˈɔːn/      # exact sounds, in slashes (Kokoro's phoneme alphabet)
    Zettlab: Zet lab        # or just a sound-it-out spelling
```

Slashes mean exact phonemes. Handy pieces for the British voices: `a` as in *cat*, `ɛ` as in *bed*, `ə` the lazy "uh", `Q` as in *low*, `ʤ` as in *jam*, `ˈ` before the stressed syllable. American voices use `æ` for *cat* and `O` for *low* instead. If that's too fiddly, a respelling like `An juh low` works with any voice.

### How she talks

Her personality lives in two files you can edit: `prompts/stella_system.md` (who she is, the rules) and `prompts/stella_examples.md` (a dozen example exchanges showing how she sounds when she's sassy, quick, or sincere). The examples teach her voice better than rules do, so if she's drifting, edit those. On top of that, Stella cuts assistant-speak before she says it ("I'm here to help", "feel free to", "as an AI"), notices when she's overusing a nickname, an opener, or a topic you didn't bring up and nudges herself off it, and greets you based on the time of day.

### Voices

Her voice engine is swappable: Kokoro (default, instant), Chatterbox (local, more human, can clone a voice), ElevenLabs (cloud), or any OpenAI-style voice server. One line in config. Setup and a side-by-side bake-off script: [docs/VOICES.md](docs/VOICES.md). To give her a voice that's hers (a designed or recorded clip Chatterbox clones, or a blend of Kokoro voices), use `scripts/make_voice.py` and `tts.custom_voice`: see "Her own voice" in [docs/VOICES.md](docs/VOICES.md). The Kokoro voices:

`lang_code: b` (British): `bf_emma`, `bf_alice`, `bf_isabella`, `bf_lily`, `bm_george`, `bm_daniel`, `bm_lewis`, `bm_fable`

`lang_code: a` (American): `af_heart`, `af_bella`, `af_nicole`, `af_sarah`, `am_adam`, `am_michael`, `am_fenrir`

Make sure the voice prefix matches the language code (`b` voices need `lang_code: b`).

### Personality

Stella's personality is in [`prompts/stella_system.md`](prompts/stella_system.md). Edit it freely. It's plain English.

## VRAM budget (RTX 4080 Laptop, 12GB)

| Part | Approx VRAM |
|---|---|
| Whisper `small.en` (float16) | ~1 GB |
| `qwen3:8b` (Q4) | ~5.5-6 GB |
| Kokoro | ~0.5 GB (or runs on CPU) |
| **Total with Kokoro** | **~7-8 GB**, plenty of headroom |
| Chatterbox instead of Kokoro | ~3 GB, so **~11 GB**: too tight with Windows and other apps |

With Chatterbox on 12 GB, run Whisper on the CPU and shrink Ollama's memory (the recipe is in [docs/VOICES.md](docs/VOICES.md)). At boot, Stella shows how much GPU memory other programs are using and names GPU-hungry apps (KoboldCpp, LM Studio, Medal, Wallpaper Engine...). On an 8GB card, use Kokoro, `stt.model: base.en`, or Whisper on CPU (`stt.device: cpu`).

## Troubleshooting

**"cublas64_12.dll not found" or a cuDNN error**
Stella automatically falls back to running Whisper on the CPU, so it still works, just slower. To fix GPU Whisper, make sure step 3 worked: `check_setup.py` should say `PyTorch CUDA: NVIDIA GeForce RTX...`. If it says no CUDA, run `pip uninstall torch` and redo step 3.

**Stella doesn't hear me (hands-free)**
Check you're using the right mic (`audio.input_device`, numbers from `check_setup.py`). If she hears you but ignores you in name-check mode, set `wake.show_ignored: true` to see what Whisper thought you said; if it keeps spelling her name oddly, add that spelling to `wake.names`. You can also lower `vad.threshold` to `0.4`.

**Stella wakes up on her own / from YouTube or Discord**
In name-check mode, anything that starts with "Stella" counts, including other people. Train the real wake word ([docs/WAKE_WORD.md](docs/WAKE_WORD.md)). With the wake word model, raise `wake.threshold`. If the boot log and status show `(double clap)`, it was clap wake: set `wake.clap_sensitivity: low`, or turn `wake.show_claps` on to see which sound fooled it.

**Push-to-talk mode doesn't hear me / never starts recording**
Your mic might be too quiet for the auto-calibrated threshold. Look at the `mic threshold` number at boot, then set `audio.energy_threshold` in the config to something lower (try `0.005`).

**Stella cuts me off mid-sentence**
Raise `audio.silence_seconds` to `1.2` or so.

**Push-to-talk starts recording from background noise**
Set `audio.energy_threshold` higher (try `0.02`), or lower your mic gain. (Hands-free mode uses a speech detector instead, so this shouldn't happen there.)

**"couldn't reach the LLM"**
Ollama isn't running, or the model name is wrong. Open the Ollama app, or run `ollama list` to see what you have.

**She says a word wrong (your name, a brand)**
Add it to `tts.pronounce` (see Pronunciation above). For Kokoro, also install [espeak-ng](https://github.com/espeak-ng/espeak-ng/releases) (the `.msi`); it's Kokoro's fallback for words it doesn't know.

**Everything got really slow (a few words a second, long silences before she talks)**
The GPU is out of memory, so Windows is spilling into system RAM. Look at the `[boot] GPU memory` line and close what it names (KoboldCpp especially). With Chatterbox on a 12 GB card, follow the recipe in [docs/VOICES.md](docs/VOICES.md).

**"config.local.yaml has a formatting problem on line N"**
YAML wants consistent spaces: everything under a section (like `tts:`) indented by the same amount, spaces not tabs, and a colon after every name. Only one `tts:` (or `llm:`, etc.) section per file.

**She keeps saying the same line, or keeps bringing up one topic**
She tracks that herself and nudges off it, and lines she already said aren't spoken again. If a phrase still sticks, check `prompts/stella_examples.md` and your `about_me.md` for it.

**No tray icon**
Look for the `[boot] tray icon:` line. If it says pystray or Pillow isn't installed, run `pip install pystray Pillow` in her venv (Stella.exe does this by itself after an update). Windows may also tuck new icons under the **^** arrow by the clock: drag hers out to keep it in view.

**Hide console does nothing**
On Windows 11, when Windows Terminal is the default terminal, the console is a Terminal tab that Windows won't let her hide. Set Settings > System > For developers > Terminal to **Windows Console Host** and it works.

**Replies are slow to start**
Check the timing line after each reply. If `first word` is big, the LLM is the bottleneck (try a smaller model, or make sure `disable_thinking: true` for Qwen3). If `stt` is big, Whisper's on CPU or the model's too large.

## Project layout

```
StellaAI/
├── main.py                 boot: loads everything, then runs the mode you picked
├── launch.py               what Stella.exe runs: update from GitHub, then main.py (--no-update skips it)
├── module.json             how a hub app on this PC installs, starts, checks and stops her (the app standard)
├── updater.py              self-update for installed copies (only ever a clean copy of main)
├── Stella.exe              tiny launcher for installed copies (source in launcher/)
├── installer/              Stella-Setup.exe: Inno Setup script, its steps, build and test scripts
├── config.yaml             all settings (shared defaults)
├── config.local.yaml       YOUR settings and note folders (gitignored; start from config.local.example.yaml)
├── prompts/stella_system.md   Stella's personality
├── prompts/stella_examples.md example exchanges: how she sounds (edit these to tune her voice)
├── prompts/about_me.md     private notes about you (gitignored; start from about_me.example.md)
├── models/                 wake word model goes here (hey_stella.onnx)
├── stella/
│   ├── core.py             one turn: your words in, her spoken reply out (shared by every mode)
│   ├── modes.py            typing, push-to-talk and hands-free loops
│   ├── listener.py         hands-free: always-on mic, wake, follow-up, barge-in
│   ├── echo.py             echo canceller + speakers-vs-headphones detection
│   ├── wake.py             "Hey Stella" model + name check
│   ├── clap.py             clap twice to wake her (double-clap detector)
│   ├── vad.py              Silero voice detector
│   ├── audio.py            push-to-talk mic
│   ├── player.py           gapless audio output + natural pauses
│   ├── sounds.py           chimes, timer ding, thinking sound
│   ├── stt.py              Whisper speech-to-text
│   ├── brain.py            talks to the local LLM
│   ├── models.py           the model picker: installed models, will it fit the GPU, switching, your saved pick
│   ├── attachments.py      files you attach on her page: read, checked, saved, and handed to her brain
│   ├── speak.py            voice pipeline: chunks in, gapless audio out
│   ├── voices.py           the voice engines: Kokoro, Chatterbox, ElevenLabs, OpenAI-style
│   ├── voiceclip.py        her own voice: checking and tidying the clip Chatterbox clones
│   ├── text.py             sentence chunking, think-tag filter, cleanup, numbers out loud
│   ├── style.py            keeping her human: no assistant-speak, no repeats, greetings
│   ├── goodbye.py          "save tonight's chat?" when you say goodbye after a long chat
│   ├── gpucheck.py         boot warning when other apps hog GPU memory
│   ├── config.py           loads config.yaml + config.local.yaml
│   ├── knowledge.py        indexes your notes for search
│   ├── semantic.py         meaning search for your notes (Ollama embeddings, cached)
│   ├── memory.py           conversation log, facts about you, saving new notes to her vault folder
│   ├── chats.py            her page's chats: one file each in chats/, the open chat and her memory of it
│   ├── web.py              her page: local server + live event stream (+ phone access over Tailscale)
│   ├── web/index.html      the page itself
│   ├── web/markdown.js     safe markdown for her replies (escapes everything first, web links only)
│   ├── web/manifest.webmanifest, web/sw.js, web/icons/   the installable phone app (home screen icon)
│   ├── remote.py           keychain remote endpoint (token, LAN only, off by default)
│   ├── tray.py             the icon by the clock: her page, mute, console, restart, quit
│   ├── appwindow.py        her page in its own window (Edge or Chrome app mode), or a browser tab
│   ├── paths.py            where her data lives (%APPDATA%\Stella on Windows) and the one-time copy there
│   ├── standard.py         the app standard: --engine, /api/ping, /api/quit, port 8766
│   ├── busy.py             "she's saving right now", for her ping
│   └── tools/              things Stella can DO: timers, alarms, apps, system, media, notes, memory
├── voices/                 voice clips for Chatterbox to clone (WAVs gitignored)
├── scripts/
│   ├── check_setup.py      diagnose your install
│   ├── voice_test.py       voice bake-off: same lines, every engine, timed
│   ├── voice_audition.py   audition cloned voices for Chatterbox
│   ├── make_voice.py       make her own voice: record, prep, check a clip, or blend Kokoro voices
│   ├── voice_server.py     Chatterbox's voice server (runs in .venv-voice; Stella starts it)
│   ├── transcribe_videos.py  turn a folder/zip of videos into one transcript
│   ├── remote_token.py     make a token for the keychain remote
│   └── phone_token.py      make the phone key, or print the link that pairs your phone
├── hardware/esp32_remote/  the keychain remote: ESP32 sketch + setup notes
├── tests/                  run with: python -m pytest (GitHub Actions runs them too)
└── docs/                   ROADMAP.md, VOICES.md, WAKE_WORD.md, MODELS_AND_FILES.md
```

## Rules for this repo

- **Never commit models.** They go in `models/` (gitignored) or wherever Ollama keeps them. The one exception is the tiny wake word model, `models/hey_*.onnx`.
- **Never commit secrets.** API keys go in `.env` (gitignored). Copy `.env.example` to start.
- **Never commit personal data.** Memory files, logs, and recordings go in her data folder (`%APPDATA%\Stella` on Windows; `data/` elsewhere), `logs/`, `recordings/` (all outside git or gitignored). Personal settings and note folders go in `config.local.yaml` (gitignored).

## License

[MIT](LICENSE). The models and voices Stella downloads (Qwen3, Whisper, Kokoro, Chatterbox, Silero VAD, openWakeWord) come under their own licenses.
