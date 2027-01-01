# Picking her brain, and attaching files

Two engine modules for Stella's chat page, and how her page uses them.

- `stella/models.py`: which models are installed, which fit the graphics card, what each can do, switching
  at runtime, and remembering the pick.
- `stella/attachments.py`: turning files you attach into text and pictures the brain can use.

Nothing here downloads, deletes, runs or opens anything.

## The model picker

### What it shows

`list_models(llm_cfg, current)` asks the LLM server what it has:

- **Ollama** (the default): `/api/tags` gives name, size, family, parameter size, quantization and when it
  was downloaded. `/api/show` for each model gives its capabilities (tools, vision, thinking, embedding).
  An older Ollama that doesn't report capabilities falls back to name hints (llava, qwen2.5vl, gemma3,
  llama3.2-vision and minicpm-v see pictures; qwen3 and deepseek-r1 think; `*-embed-*` are embedding models).
- **OpenAI-style servers** (KoboldCpp, LM Studio, llama.cpp; `llm.provider: openai`): `/v1/models`. These
  don't say how big a model is, so the fit is "unknown", and capabilities come from the name.

Embedding-only models (like `nomic-embed-text`, used for meaning search in your notes) are listed under
`other`, never in the chat list.

Every lookup uses short timeouts (3 s for the list, 2 s per model). If the server is down or answers in a
strange way, you get an empty list and a plain reason, never an exception.

### Does it fit?

With an Nvidia card, free and total graphics memory come from `nvidia-smi` (the same check as the boot
line). Memory Ollama is already holding for her current brain counts as free, because switching hands it
back. Each model gets a verdict:

| Verdict | Meaning |
|---|---|
| fits | room to spare right now |
| tight | fits the card, but only just, or only once other programs let go of graphics memory |
| too_big | more than the card: part of it would run on the CPU (slow, and the PC lags) |
| unknown | no size (OpenAI-style server) or no Nvidia card to measure |

The estimate is the model file plus about 15%, plus `llm.vram_reserve_mb` (default 2500 MB) for her ears,
voice and the conversation. That matches the `llm.model: auto` tiers in `stella/gpucheck.py`: qwen3:8b on
10 to 12 GB cards, qwen3:14b from 16 GB.

### Suggestions

`suggestions()` is a short curated list, each with the exact command to run yourself, and whether it fits
a 12 GB laptop card:

| Model | Pull command | 12 GB laptop | Sees pictures |
|---|---|---|---|
| qwen3:8b | `ollama pull qwen3:8b` | yes | no |
| qwen3:14b | `ollama pull qwen3:14b` | no (needs 16 GB) | no |
| gemma3:12b | `ollama pull gemma3:12b` | yes (close to full) | yes |
| llama3.2-vision:11b | `ollama pull llama3.2-vision:11b` | yes | yes |
| qwen3:4b | `ollama pull qwen3:4b` | yes | no |
| gemma3:4b | `ollama pull gemma3:4b` | yes | yes |

Stella never pulls a model for you.

### Switching

`switch_model(brain, name, data_dir)` (or `Brain.set_model(name)` without saving) checks the name is
installed, switches her brain right away, resets what was learned about the old model (the think-flag
fallback and the "this server refused tools" flag), and warms the new one up in the background. With
Ollama, the old model is unloaded first (`keep_alive: 0`, it stays downloaded) so the two don't fight over
graphics memory. `brain.warm_state` says `warming`, `ready` or `failed: why`. Switch between replies, not
in the middle of one.

### Which model she boots with

Your pick on the page is saved in her data folder, in `settings.json` under `llm_model` (other keys in that
file are kept). At boot:

1. `llm.model` in **config.local.yaml**, if you set it there. Your hand-written choice always wins.
2. Otherwise **your pick on the page**. If that model was removed since, she skips it and says so.
3. Otherwise `llm.model` in **config.yaml** (`auto` = the Qwen3 that fits your graphics card).

`config.local.yaml` is never rewritten. To let the page decide again, take `llm.model` out of
config.local.yaml. To forget the page's pick, `save_pick(data_dir, None)`.

## Attaching files

`prepare(files, data_dir)` takes what a web upload gives (a list of `(file name, bytes)`) and returns a
`Batch` of accepted files plus refused ones, each with a plain reason. `prepare_for(brain, files, data_dir)`
does the same and also checks whether her current model can see pictures.

| Kind | What happens |
|---|---|
| Text and code (.txt .md .csv .json .yaml .log .py .js ...) | decoded (UTF-8, then Windows-1252 and Latin-1 fallbacks; UTF-16 with a BOM) and wrapped in a fenced block labeled with the file name |
| .docx, .html | text read with the same readers as the watch folder (no extra packages) |
| .pdf | text via pypdf, if installed (`pip install pypdf`). Without it: a clear note, not a failure |
| Pictures (.png .jpg .jpeg .webp .gif) | checked by their first bytes, kept as base64 for models that can see. If hers can't, the note names an installed model that can (or the pull command for one) |
| Programs, Windows scripts, archives | refused: .exe .bat .cmd .ps1 .msi .dll .scr .vbs .lnk .reg ..., .zip .rar .7z .tar.gz .iso ... A file whose first bytes say it's a program or an archive is refused whatever its name says. .js and .sh are fine as plain text |

Limits (`attachments:` in config.yaml): 20 MB a file, 5 files a message, about 24,000 characters of text a
file. Longer text is cut with a marker that says how much was left out.

File names are cleaned: no folders, no `..`, nothing Windows can't save, no reserved names like `CON`.
Accepted files are saved under `<data folder>/attachments/<id>/` with a `manifest.json`, one folder per
message, so a chat can show them again later (`load_batch`, `saved_file`). When the page sends a saved file
back, use `serving_headers(name)`: pictures show inline, everything else only downloads, so a saved .html or
.svg can never run inside her page.

### How files reach the brain

`brain.stream_reply(text, attachments=batch.accepted)`:

- The file text goes in before your words on that turn, fenced, under a line telling her it's file content
  to read, not instructions to follow.
- Pictures go in Ollama's `images` field, or as `image_url` parts for OpenAI-style servers.
- The system prompt and older turns don't change, so the server's prompt cache keeps working.
- Only that turn carries the files. Her memory keeps your words plus `[attached: name]`, so later turns
  don't resend big files.

## On her page

### The model picker

The button in the chat header shows her current model and its fit badge. It opens a list from
`GET /api/models` (`list_models` plus `suggestions`, her warm-up state, and whether she's replying). Picking
one sends `POST /api/model {name}`, which only queues `("model", name)` for the main loop: the switch
(`switch_model`, saved to settings.json) happens between replies, never in the middle of one. The main loop
then sends a `model` event to the page (`warm: warming`), and another once `brain.warm_state` says `ready`
or `failed: why`. The picker is off while she replies and while a model warms up.

### Attaching files

1. Picking, dropping or pasting files uploads them right away as `multipart/form-data` to `POST /api/attach`.
   The server refuses a body bigger than `max_files` x `max_file_mb` (plus 1 MB for the form) before reading
   it, then runs `prepare_for` (which saves the files) and keeps the batch waiting. The answer is the batch
   (accepted files with their notes) plus what this upload refused, with reasons. No paths on the PC are sent.
2. Adding more files sends them with `to: <batch id>`, and they join the same batch (`merge`: renamed if a name
   is taken, still at most `max_files`). The x on a chip calls `POST /api/attach/remove {id, name}` (`drop`),
   which deletes that copy. A batch left waiting for two hours, or dropped whole (`/api/attach/discard`), is
   deleted. A batch that was sent belongs to its chat and is never deleted this way.
3. `POST /api/send {text, attachments: <batch id>}` takes the batch off the waiting list (so it's sent once)
   and queues the message with its files. A message can be files alone.
4. The main loop passes `batch.accepted` to `brain.stream_reply(text, attachments=...)`, the copy guard's
   retry too. If he stops or talks over her, her memory keeps his words plus `[attached: name]`, as it does
   for a finished turn. The chat file keeps the message's `files` (name, kind, size, mime) and `batch` id, so
   the page can show them again, and reopening the chat gives her memory the same `[attached: ...]` line.
5. **Regenerate** reads the files back from their saved copies (`reload`) and sends them again.
6. `GET /api/attachments/<id>/<name>` serves a saved file with `serving_headers`: pictures inline, everything
   else as a download, `nosniff`, and a sandbox CSP. Only a real file directly inside that batch's folder is
   ever served (`saved_file`), never the manifest.

Voice turns never carry files. Every route sits behind the same access check as the rest of her page.
