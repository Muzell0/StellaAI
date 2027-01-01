# Stella's voices

Her voice is swappable. Pick one with `tts.engine` (put it in `config.local.yaml` to keep it personal):

| Engine | Where it runs | Sounds | Speed | Cost | Setup |
|---|---|---|---|---|---|
| `kokoro` (default) | your GPU | clean, a bit "narrator" | instant | free | none |
| `chatterbox` | your GPU, own venv | more human, laughs/sighs, can clone a voice | ~0.3 to 1 s per sentence | free | below |
| `elevenlabs` | their cloud | the best out there | fast | free tier ~10 min/month, then paid | API key |
| `openai` | any OpenAI-style voice server | depends on the server | depends | depends | point `base_url` at it |
| `voicestudio` | your GPU, the Voice Studio app | your own cloned or designed voice | about a sentence at a time | free | open the app |
| `pyttsx3` | Windows | robotic | instant | free | none |

If the engine you picked can't start (missing venv, bad key, no internet), Stella tells you why and falls back to Kokoro instead of going silent.

**Hear them side by side** (same lines, timed, saved as WAVs in `voice_test/` in her data folder, `%APPDATA%\Stella` on Windows):

```powershell
python scripts/voice_test.py kokoro chatterbox
```

---

## Chatterbox (local, more human)

Chatterbox needs very specific versions of PyTorch and transformers that would break Stella's main venv. So it gets its **own** venv, `.venv-voice`, and runs as a small voice server. Stella starts and stops that server for you; you never run it by hand.

One-time setup, from the StellaAI folder (in a normal terminal, **not** inside Stella's `.venv`):

```powershell
cd C:\Users\you\StellaAI
py -3.11 -m venv .venv-voice
.venv-voice\Scripts\activate
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install chatterbox-tts
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
deactivate
```

The last check should print `CUDA: True`. Installing CUDA PyTorch *first* matters: Chatterbox asks for exactly torch 2.6.0, and the CUDA build already counts, so pip leaves it alone instead of swapping in a CPU-only one.

Then switch her over in `config.local.yaml`:

```yaml
tts:
  engine: chatterbox
```

First start downloads the model (a few hundred MB), so give it a minute. After that it loads in seconds. If anything goes wrong, the voice server's log is `voice_server.log` in her data folder (`%APPDATA%\Stella` on Windows).

**GPU memory (read this on a 12 GB card).** Stella's brain (Qwen 8B, ~6 GB), her ears (Whisper), and Chatterbox all share the GPU. On 12 GB they don't quite fit, and when the GPU overflows, Windows quietly spills into system RAM and *everything* crawls (2 to 3 words a second, 15+ seconds before she speaks). Stella's boot line `[boot] GPU memory: ...` tells you what else is using it. To make room:

1. Close other GPU-heavy apps: KoboldCpp, LM Studio, Medal's instant replay, Wallpaper Engine. Stella names them at boot.
2. Store Qwen's conversation memory at half size (no real quality loss), then fully quit and reopen Ollama:
   ```powershell
   setx OLLAMA_FLASH_ATTENTION 1
   setx OLLAMA_KV_CACHE_TYPE q8_0
   ```
3. Move Whisper to the CPU in `config.local.yaml` (her hearing takes ~1 s instead of ~0.3 s):
   ```yaml
   stt:
     device: cpu
     compute_type: int8
   ```

On 16 GB+ cards none of this is needed.

**Settings** (`tts.chatterbox` in config):

| Setting | What it does |
|---|---|
| `model` | `turbo` (default): faster, lighter, understands tags like `[laugh]`, `[chuckle]`, `[sigh]`. `standard`: slower, has the emotion dial below. |
| `voice_clip` | A ~10 second WAV of the voice you want (clean, one speaker, no music), e.g. `voices/stella.wav`. Empty = Chatterbox's built-in voice. WAVs are gitignored. |
| `exaggeration` | `standard` only. 0.3 calm, 0.5 normal, 0.7+ dramatic. Higher also talks faster. |
| `cfg_weight` | `standard` only. Lower (about 0.3) = slower and more deliberate; pair it with high exaggeration. |

Only clone voices you have the right to use (your own, a friend who said yes, a voice you made).

### Picking her voice

Chatterbox copies the **delivery** of the clip, not just the sound: a flat clip gives a flat Stella, a clip with some sass gives her sass. Audition options side by side:

```powershell
python scripts/voice_audition.py                                  # every Kokoro voice as a seed (free, local)
python scripts/voice_audition.py --voices af_heart bf_isabella    # just a few
python scripts/voice_audition.py --clip voices/designed.wav       # your own clip(s)
```

Each one says two Stella lines (one sassy, one soft). Results are saved in `voice_test/audition/` in her data folder. Ways to get a clip with real attitude: design one with ElevenLabs' Voice Design (describe the voice and delivery, download one sample, done), or have a friend read something sarcastic for 15 seconds (with their OK).

---

## Her own voice

Out of the box she borrows a stock voice (Kokoro's `bf_emma`, or Chatterbox's built-in one). To give her a voice that's *hers*, point `tts.custom_voice` at it in `config.local.yaml`. It works whichever engine she's on, so switching engines keeps her voice wherever that engine can do it:

```yaml
tts:
  custom_voice:
    clip: voices/stella.wav          # Chatterbox clones this clip
    kokoro_voice: voices/stella.pt   # Kokoro uses this blended voice
    elevenlabs_voice_id: ""          # ElevenLabs uses this voice (or ELEVENLABS_VOICE_ID in .env)
    voicestudio_voice: ""            # Voice Studio uses this saved voice (by name)
```

Set only the ones you have. A file that's missing (or the wrong kind) is skipped with a warning at boot, and that engine keeps its stock voice, so a typo never leaves her silent. With Chatterbox, the boot log also tells you if the clip is too short, clipped, too quiet, or noisy.

Everything is made with one script, `scripts/make_voice.py`. Pick a way:

**1. Design a voice, then clone it locally (best sound, free after the first step).** On elevenlabs.io, open Voice Design, describe her ("young British woman, dry and sarcastic, warm underneath, speaks quickly") with a sassy line for her to read, and download the preview you like. Then tidy it into a clip:

```powershell
python scripts/make_voice.py prep C:\Users\you\Downloads\stella_design.mp3
```

That trims the silence at both ends, evens out the volume, keeps the best ~15 seconds (cut at a pause), and saves `voices/stella.wav` as mono 24 kHz. Then set `custom_voice.clip: voices/stella.wav` and `tts.engine: chatterbox`. Prefer to stay on ElevenLabs instead? Save the designed voice to your library and put its ID in `custom_voice.elevenlabs_voice_id`. Same voice, but every sentence goes through their cloud and uses credits.

**2. Record a voice.** Yours, or a friend who said yes:

```powershell
python scripts/make_voice.py record              # reads 15 s from your default mic
python scripts/make_voice.py record --device 1   # a specific mic (numbers from check_setup.py)
```

It shows four lines to read (mixed moods, because Chatterbox copies the delivery as well as the sound), counts down, records, then saves the tidied clip as `voices/stella.wav` and the untouched take as `voices/stella.raw.wav`. Quiet room, mic about a hand's width away, no music. It won't overwrite an existing clip without `--force`.

**3. Blend Kokoro voices (no cloning, instant, no extra setup).** Kokoro voices can be mixed, so you can make one nobody else has:

```powershell
python scripts/make_voice.py blend bf_emma:0.6 bf_isabella:0.4
```

That saves `voices/stella.pt`. Set `custom_voice.kokoro_voice: voices/stella.pt` and keep `tts.kokoro.lang_code` matching the accent (`b` British, `a` American). Mixing accents works but can sound odd.

**Check any clip** with `python scripts/make_voice.py check voices/stella.wav`, and **hear the result** with `python scripts/voice_test.py chatterbox` (or `kokoro`).

Rules: only use a voice you have the right to use (your own, someone who agreed, or one you designed), never a real person's voice without their OK. Stella ships with no voice samples. WAV and `.pt` files are gitignored, so whatever you make stays on your machine.

---

## ElevenLabs (cloud)

1. Make an account at elevenlabs.io and create an API key.
2. Put it in `.env` (never in a config file): `ELEVENLABS_API_KEY=sk_...`
3. Pick a voice in their library and copy its **voice ID**.
4. In `config.local.yaml`:

```yaml
tts:
  engine: elevenlabs
  elevenlabs:
    voice_id: your-voice-id
    model: eleven_flash_v2_5     # fastest. eleven_v3 = most expressive
```

Trade-offs: every sentence she says goes to ElevenLabs over the internet, she goes quiet if your connection drops (Stella falls back to Kokoro at startup, not mid-sentence), and the free tier runs out fast if you talk to her a lot.

---

## Any OpenAI-style voice server

Lots of local voice servers copy OpenAI's `/v1/audio/speech` API (Kokoro-FastAPI, Orpheus servers, and others). Run one, then:

```yaml
tts:
  engine: openai
  openai:
    base_url: http://127.0.0.1:5005/v1
    model: whatever-the-server-wants
    voice: whatever-voice-name
```

Stella asks for WAV and adapts to whatever sample rate the server sends.

---

## Voice Studio (local, your own voice)

[Voice Studio](https://github.com/debpalash/VoiceStudio) is a desktop app that clones a voice from a 5 to 15 second clip, or designs one from a description, and runs it on your GPU. Make her voice in the app and save it (say, as Stella), keep the app open, then in `config.local.yaml`:

```yaml
tts:
  engine: voicestudio
  custom_voice:
    voicestudio_voice: Stella     # the voice's name in Voice Studio
```

That's all: the address (`http://127.0.0.1:3900/v1`) and model are filled in. `model: tts-1` uses whichever engine is picked in Voice Studio; put an engine name like `omnivoice` under `tts.voicestudio.model` to pin one.

Things to know:

- It makes a sentence at a time, so her first word comes a little later than with Kokoro.
- It shares the GPU with her brain and Whisper. On a 12 GB card the default engine (about 6 GB) gets tight next to an 8B model; the lighter OmniVoice GGUF engine in Voice Studio, or its "offload to RAM after generation" setting, helps.
- If the app isn't open when she boots, she says so and falls back to Kokoro.
- The default OmniVoice weights are for non-commercial use, which is fine for her.
