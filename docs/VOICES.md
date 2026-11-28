# Stella's voices

Her voice is swappable. Pick one with `tts.engine` (put it in `config.local.yaml` to keep it personal):

| Engine | Where it runs | Sounds | Speed | Cost | Setup |
|---|---|---|---|---|---|
| `kokoro` (default) | your GPU | clean, a bit "narrator" | instant | free | none |
| `chatterbox` | your GPU, own venv | more human, laughs/sighs, can clone a voice | ~0.3 to 1 s per sentence | free | below |
| `elevenlabs` | their cloud | the best out there | fast | free tier ~10 min/month, then paid | API key |
| `openai` | any OpenAI-style voice server | depends on the server | depends | depends | point `base_url` at it |
| `pyttsx3` | Windows | robotic | instant | free | none |

If the engine you picked can't start (missing venv, bad key, no internet), Stella tells you why and falls back to Kokoro instead of going silent.

**Hear them side by side** (same lines, timed, saved as WAVs in `data/voice_test/`):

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

First start downloads the model (a few hundred MB), so give it a minute. After that it loads in seconds. If anything goes wrong, the voice server's log is `data/voice_server.log`.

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

Each one says two Stella lines (one sassy, one soft). Results are saved in `data/voice_test/audition/`. Ways to get a clip with real attitude: design one with ElevenLabs' Voice Design (describe the voice and delivery, download one sample, done), or have a friend read something sarcastic for 15 seconds (with their OK).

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
