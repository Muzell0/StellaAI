"""Stella's brain: talks to a local LLM server.

Two ways to talk to it:
- "ollama": Ollama's native API. Lets us hard-disable Qwen3's hidden "thinking", keep the
  model loaded in VRAM between messages, and read real speed stats. Default for Ollama.
- "openai": the OpenAI-compatible API. Works with KoboldCpp, LM Studio, llama.cpp server,
  vLLM, and Ollama too. Swap servers by changing `llm.base_url` in config.yaml.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Iterator

import httpx

from .config import ROOT
from .style import StyleTracker, dedupe_history, drop_repeats, scrub
from .text import ThinkFilter

MAX_TOOL_ROUNDS = 3
FINAL_ROUND_NOTE = ("You've already used your tools for this. Don't call any more: answer him now, in your own "
                    "words, with what the tool results above told you (or say plainly what you couldn't find).")


class BrainFormatError(RuntimeError):
    """The server answered, but not in the format this provider expects (wrong llm.provider)."""


def _call_key(call: dict) -> str:
    fn = call.get("function") or {}
    args = fn.get("arguments")
    if not isinstance(args, str):
        args = json.dumps(args or {}, sort_keys=True)
    return f"{fn.get('name', '')}:{args}"


def _without_tool_turns(messages: list[dict]) -> list[dict]:
    """The same conversation minus tool calls and tool results, for a server that doesn't take tools."""
    out = []
    for m in messages:
        if m.get("role") == "tool":
            continue
        if m.get("tool_calls"):
            if m.get("content"):
                out.append({"role": m["role"], "content": m["content"]})
            continue
        out.append(m)
    return out


def explain_error(e: Exception, model: str = "") -> tuple[str, str]:
    """A plain console line for a brain failure, and the hint that goes under it."""
    name = type(e).__name__
    text = str(e) or name
    low = text.lower()
    if isinstance(e, BrainFormatError):
        return f"couldn't read the LLM's answer: {text}", "Check llm.provider and llm.base_url in config.yaml."
    if "not found" in low and "model" in low:
        pull = f" Run: ollama pull {model}" if model else ""
        return f"the LLM server doesn't have that model: {text}", f"Check llm.model in config.yaml.{pull}"
    if "timeout" in name.lower() or "timed out" in low:
        return f"the LLM took too long to answer ({text})", "Is the model too big for the GPU? Try a smaller llm.model."
    if ("connect" in name.lower() or "refused" in low or "connection" in low
            or isinstance(e, (ConnectionError, OSError))):
        return (f"couldn't reach the LLM: {text}",
                "Is Ollama (or KoboldCpp) running? Check llm.base_url and llm.model in config.yaml.")
    return f"the LLM call failed: {text}", "Check llm.base_url, llm.model and llm.provider in config.yaml."


def clean_pasted(text: str) -> str:
    """Undo junk that sneaks in when text is copied out of a web page or chat app: escaped
    markdown (\\- \\* \\_ \\# and friends) and HTML space codes. Without this, {user\\_name} would
    never get replaced with your name, and a pasted list reads as "\\- Who I am"."""
    import re
    text = text.replace("&#x20;", " ").replace("&nbsp;", " ")
    return re.sub(r"\\([-*_#>`\[\]().!+|{}~])", r"\1", text)


class Brain:
    def __init__(self, llm_cfg: dict, assistant_cfg: dict, tools=None) -> None:
        # "localhost" on Windows tries IPv6 first; Ollama only listens on IPv4, so every request
        # waits ~2s for IPv6 to fail before falling back. 127.0.0.1 goes straight to IPv4.
        self.base_url = llm_cfg.get("base_url", "http://127.0.0.1:11434/v1").rstrip("/")
        self.base_url = self.base_url.replace("://localhost", "://127.0.0.1")
        self.api_key = llm_cfg.get("api_key", "local")
        self.model = llm_cfg.get("model", "qwen3:8b")
        if str(self.model).lower() == "auto":       # the best Qwen3 for this graphics card
            from .gpucheck import resolve_brain
            self.model = resolve_brain(llm_cfg)
        self.temperature = float(llm_cfg.get("temperature", 0.7))
        self.max_tokens = int(llm_cfg.get("max_tokens", 400))
        self.history_turns = int(llm_cfg.get("history_turns", 12))
        self.disable_thinking = bool(llm_cfg.get("disable_thinking", True))
        self.keep_alive = llm_cfg.get("keep_alive", "30m")
        # How much conversation the model can hold at once. Her prompt alone is ~3,400 tokens (personality,
        # examples, about you, tool list), so a small default would quietly cut off the start of it.
        self.num_ctx = int(llm_cfg.get("num_ctx", 8192) or 0)

        provider = llm_cfg.get("provider", "auto")
        if provider == "auto":
            provider = "ollama" if ":11434" in self.base_url else "openai"
        self.provider = provider

        self.name = assistant_cfg.get("name", "Stella")
        self.user_name = str(assistant_cfg.get("user_name") or "").strip() or "boss"   # no name set yet
        prompt_file = Path(assistant_cfg.get("system_prompt_file", "prompts/stella_system.md"))
        if not prompt_file.is_absolute():
            prompt_file = ROOT / prompt_file
        self.prompt_template = clean_pasted(prompt_file.read_text(encoding="utf-8"))

        # Private background about the user (gitignored). Optional: skipped if the file is missing.
        about_file = Path(assistant_cfg.get("about_file", "prompts/about_me.md"))
        if not about_file.is_absolute():
            about_file = ROOT / about_file
        self.about = clean_pasted(about_file.read_text(encoding="utf-8")).strip() if about_file.exists() else ""

        # Her character bible: example exchanges showing how she sounds (editable, optional).
        ex_file = Path(assistant_cfg.get("examples_file", "prompts/stella_examples.md"))
        if not ex_file.is_absolute():
            ex_file = ROOT / ex_file
        self.examples = clean_pasted(ex_file.read_text(encoding="utf-8")).strip() if ex_file.exists() else ""
        self.extra_prompt = ""      # added by main, e.g. what her voice can do ([laugh], [sigh])
        self.facts = None           # stella.memory.FactStore: facts he asked her to remember (set by main)
        self.style = StyleTracker(self.user_name) if llm_cfg.get("style_notes", True) else None

        self.tools = tools if (tools is not None and getattr(tools, "tools", None)) else None
        self.last_tool_calls: list[tuple[str, dict, str]] = []
        self._tool_calls: list[dict] = []
        self.on_tool = None  # optional callback(phase, name, args, result): the web page's tool cards

        self.history: list[dict] = []
        self.last_stats: dict = {}
        self._send_think = True  # flips off if the server doesn't understand the "think" field
        self._openai = None
        self._openai_tools_ok = True   # flips off if an OpenAI-style server refuses the tools field
        self._model_lock = threading.Lock()
        self.warm_state = ""           # set_model's background warmup: warming / ready / failed: why
        # One connection reused for every message instead of a new one each time.
        self._http = httpx.Client(timeout=httpx.Timeout(300.0, connect=5.0))

    # ------------------------------------------------------------------ prompts

    def _system_prompt(self) -> str:
        # Date only, NOT the time. The server caches the prompt it already read, and anything
        # that changes at the top (like the minute) forces it to re-read everything.
        today = datetime.now().strftime("%A, %B %d, %Y")
        # Plain replace instead of .format(), so a stray { or } in the prompt can't crash boot.
        prompt = (self.prompt_template
                  .replace("{name}", self.name)
                  .replace("{user_name}", self.user_name)
                  .replace("{today}", today))
        if self.examples:
            prompt += ("\n\nHow you sound, in a few examples. They show your tone only: match the vibe, the "
                       "length, and the variety, but never reuse these exact lines, jokes, or wording, and never take "
                       "facts from them. Real information (the time, timers, his notes, anything a tool can answer) "
                       "always comes from your tools:\n" + self.examples.replace("{user_name}", self.user_name))
        if self.extra_prompt:
            prompt += "\n\n" + self.extra_prompt
        if self.about:
            prompt += (f"\n\nWhat you know about {self.user_name} (use it naturally when it's relevant, "
                       f"never recite it back like a list):\n{self.about}")
        # Last, so remembering something new only changes the end of the prompt and the server can
        # keep reusing everything above it.
        facts = self.facts.prompt_block(self.user_name) if self.facts is not None else ""
        if facts:
            prompt += "\n\n" + facts
        if self.disable_thinking:
            prompt += "\n/no_think"  # Qwen3 soft switch, backup for servers without a think flag
        return prompt

    def _messages(self, user_text: str, nudge: str = "", attachments=None) -> list[dict]:
        recent = self.history[-self.history_turns * 2:]
        # Files he attached ride along on the newest message only (text first, then his words), so the
        # cached prefix (system prompt + older turns) never changes and later turns don't resend them.
        files = ""
        if attachments:
            from .attachments import context_block
            files = context_block(attachments)
        words = f"{files}\n\n{user_text}" if files else user_text
        if self.tools is not None and "get_time" in self.tools.tools and self._openai_tools_ok:
            # She looks the time up with a tool when asked. Tagging every message with the time
            # made a small model think every question was about the time.
            latest = {"role": "user", "content": words}
        else:
            # No tools: the time rides along on the newest message only, so the cached prefix
            # (system prompt + older turns) never changes.
            now = datetime.now().strftime("%I:%M %p").lstrip("0")
            latest = {"role": "user", "content": f"{words}\n\n[current time: {now}]"}
        if attachments:
            from .attachments import images_for_brain
            pictures = images_for_brain(attachments)
            if pictures and self.provider == "ollama":
                latest["images"] = [b64 for _, b64 in pictures]
            elif pictures:
                latest["content"] = [{"type": "text", "text": latest["content"]}] + [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
                    for mime, b64 in pictures]
        # A per-reply note about what she's been overusing goes right before his message, so the
        # cached part of the conversation (system prompt + older turns) never changes.
        note = self.style.note(recent, user_text) if self.style else ""
        if nudge:
            note = (note + " " + nudge).strip()
        tail = [{"role": "system", "content": note}] if note else []
        return [{"role": "system", "content": self._system_prompt()}] + dedupe_history(recent) + tail + [latest]

    # ------------------------------------------------------------------ public

    def stream_reply(self, user_text: str, nudge: str = "", attachments=None) -> Iterator[str]:
        """Yields Stella's reply piece by piece as the model generates it.

        If the model asks to use a tool, the tool runs, its result goes back to the model, and the
        model continues; everything it says along the way is streamed out as one reply.

        attachments: files he attached to this message (stella.attachments.Attachment). Their text and
        pictures go to the model on this turn only; her memory keeps his words plus "[attached: name]".
        """
        messages = self._messages(user_text, nudge, attachments)
        self.last_tool_calls = []
        if self.tools is not None and not nudge:   # a retry is the same turn, not a new one
            self.tools.ctx.last_user_text = user_text
            self.tools.ctx.turn += 1
        reply: list[str] = []

        seen_calls: set[str] = set()
        for round_no in range(MAX_TOOL_ROUNDS + 1):
            self._tool_calls = []
            last_round = round_no == MAX_TOOL_ROUNDS
            if last_round and self.tools is not None and round_no > 0:
                # Out of tool rounds: no tools this time, so the model has to answer with what it has
                # instead of going quiet after one more call.
                messages.append({"role": "system", "content": FINAL_ROUND_NOTE})
            stream = self._stream(messages, use_tools=not last_round)
            think = ThinkFilter()
            said: list[str] = []
            for piece in stream:
                piece = think.feed(piece)
                if piece:
                    if not said and reply and not reply[-1].endswith((" ", "\n")):
                        reply.append(" ")
                        yield " "
                    said.append(piece)
                    reply.append(piece)
                    yield piece
            tail = think.flush()
            if tail:
                said.append(tail)
                reply.append(tail)
                yield tail

            if not self._tool_calls or self.tools is None or last_round:
                break
            keys = {_call_key(c) for c in self._tool_calls}
            if keys <= seen_calls:
                # The exact same call(s) again: running them again won't tell it anything new.
                # Skip straight to the final round so it answers.
                messages.append({"role": "assistant", "content": "".join(said)})
                messages.append({"role": "system", "content": FINAL_ROUND_NOTE})
                self._tool_calls = []
                stream = self._stream(messages, use_tools=False)
                think = ThinkFilter()
                for piece in stream:
                    piece = think.feed(piece)
                    if piece:
                        reply.append(piece)
                        yield piece
                tail = think.flush()
                if tail:
                    reply.append(tail)
                    yield tail
                break
            seen_calls |= keys

            openai_style = self.provider != "ollama"
            if openai_style:
                messages.append({"role": "assistant", "content": "".join(said) or None, "tool_calls": [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["function"]["name"], "arguments": c["function"]["raw"]}}
                    for c in self._tool_calls]})
            else:
                messages.append({"role": "assistant", "content": "".join(said), "tool_calls": self._tool_calls})
            for call in self._tool_calls:
                fn = call.get("function") or {}
                name, args = fn.get("name", ""), fn.get("arguments") or {}
                if self.on_tool:
                    self.on_tool("start", name, args, "")
                result = self.tools.run(name, args)
                self.last_tool_calls.append((name, args, result))
                if self.on_tool:
                    self.on_tool("done", name, args, result)
                if openai_style:
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
                else:
                    messages.append({"role": "tool", "tool_name": name, "content": result})

        if attachments:
            from .attachments import history_marker
            marker = history_marker(attachments)
            user_text = f"{user_text}\n{marker}" if user_text.strip() else marker
        self.remember(user_text, "".join(reply))

    def remember(self, user_text: str, reply: str) -> None:
        """Add one exchange to her memory. Also used when he cuts her off: then `reply` is only the
        part she actually got out loud, so she doesn't think she said the rest."""
        earlier = [m["content"] for m in self.history[-12:] if m.get("role") == "assistant"]
        # She doesn't remember saying assistant-speak, or a line she already said, either.
        full = scrub((reply or "").strip())
        if not self.last_tool_calls:
            full = drop_repeats(full, earlier)
        if full:
            self.history.append({"role": "user", "content": user_text})
            self.history.append({"role": "assistant", "content": full})

    def warmup(self) -> None:
        """Loads the model into VRAM and pre-reads the system prompt so message #1 is fast."""
        messages = [{"role": "system", "content": self._system_prompt()},
                    {"role": "user", "content": "Reply with just: ok"}]
        for _ in self._stream(messages, max_tokens=1):
            pass

    def complete(self, system: str, text: str, max_tokens: int | None = None) -> str:
        """One quick job on the side (like writing up tonight's chat as a note): a fresh conversation with
        no tools, no history and no personality prompt. Nothing here goes into her memory of the chat."""
        if self.disable_thinking:
            system += "\n/no_think"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
        if self.provider == "ollama":
            stream = self._stream_ollama(messages, max_tokens, use_tools=False)
        else:
            stream = self._stream_openai(messages, max_tokens)
        think = ThinkFilter()
        out = [think.feed(piece) for piece in stream]
        out.append(think.flush())
        return "".join(out).strip()

    def reset(self) -> None:
        self.history.clear()

    # ------------------------------------------------------------------ switching models

    def llm_settings(self) -> dict:
        """The bits of llm config that find her server (for stella.models)."""
        return {"base_url": self.base_url, "provider": self.provider, "api_key": self.api_key}

    def set_model(self, name: str, *, warm: bool = True, installed: list[str] | None = None,
                  unload_previous: bool = True) -> dict:
        """Switch her brain to another installed model, right now, without a restart.

        Checks the server has it (installed: a name list to skip asking), resets what was learned about
        the old model (the think-flag fallback, the OpenAI tools-refused flag), and, when warm is on,
        loads the new one in the background (Ollama: after unloading the old one, so both don't fight over
        graphics memory). Switch between replies, not during one. Never downloads anything.

        Returns {"ok": bool, "model": str, "previous": str, "reason": str, "warming": bool}."""
        from .models import find_installed, installed_names, valid_name

        name = (name or "").strip()
        prev = self.model
        out = {"ok": False, "model": prev, "previous": prev, "reason": "", "warming": False}
        if not valid_name(name):
            out["reason"] = "that doesn't look like a model name."
            return out
        if installed is None:
            installed, why = installed_names(self.llm_settings())
            if installed is None:
                out["reason"] = f"can't check which models are installed: {why}"
                return out
        real = find_installed(name, installed)
        if real is None:
            pull = f" To get it: ollama pull {name}" if self.provider == "ollama" else ""
            out["reason"] = f"{name} isn't installed on the LLM server.{pull}"
            return out
        with self._model_lock:
            self.model = real
            self._send_think = True        # the new model may take the think flag even if the old didn't
            self._openai_tools_ok = True   # ...or tools
            self.last_stats = {}
        out.update(ok=True, model=real)
        if real == prev:
            return out
        if warm:
            out["warming"] = True
            self.warm_state = "warming"
            old = prev if (unload_previous and self.provider == "ollama") else ""
            threading.Thread(target=self._switch_in_background, args=(old, real), daemon=True,
                             name="brain-warmup").start()
        return out

    def _switch_in_background(self, old: str, new: str) -> None:
        if old:
            try:   # keep_alive 0 = let go of it now (it stays downloaded)
                self._http.post(self._ollama_root() + "/api/generate", json={"model": old, "keep_alive": 0},
                                timeout=10.0)
            except Exception:
                pass
        try:
            self.warmup()
            if self.model == new:
                self.warm_state = "ready"
        except Exception as e:
            if self.model == new:
                line, _ = explain_error(e, new)
                self.warm_state = f"failed: {line}"

    # ------------------------------------------------------------------ backends

    def _ollama_root(self) -> str:
        url = self.base_url
        return url[: -len("/v1")] if url.endswith("/v1") else url

    def _stream_ollama(self, messages: list[dict], max_tokens: int | None = None,
                       use_tools: bool = True) -> Iterator[str]:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_predict": max_tokens or self.max_tokens,
                **({"num_ctx": self.num_ctx} if self.num_ctx else {}),
            },
        }
        if self.disable_thinking and self._send_think:
            body["think"] = False
        if self.tools is not None and use_tools:
            # Always send the tools (even for warmup) so the cached prompt prefix matches.
            body["tools"] = self.tools.schemas()

        url = self._ollama_root() + "/api/chat"
        retry_without_think = False
        with self._http.stream("POST", url, json=body) as r:
            if r.status_code >= 400:
                err = r.read().decode("utf-8", "replace")
                if "think" in body and "think" in err.lower():
                    # Older Ollama or a model without a thinking switch: retry without it.
                    retry_without_think = True
                else:
                    raise RuntimeError(f"Ollama error {r.status_code}: {err.strip()}")
            else:
                for line in r.iter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        raise BrainFormatError(
                            "the LLM server answered in a format that isn't Ollama's. If it's KoboldCpp or "
                            "LM Studio, set llm.provider: openai in config.yaml") from None
                    if data.get("error"):
                        raise RuntimeError(f"Ollama error: {data['error']}")
                    msg = data.get("message") or {}
                    if msg.get("tool_calls"):
                        self._tool_calls.extend(msg["tool_calls"])
                    content = msg.get("content") or ""
                    if content:
                        yield content
                    if data.get("done"):
                        self.last_stats = _ollama_stats(data)
        if retry_without_think:
            self._send_think = False
            yield from self._stream_ollama(messages, max_tokens, use_tools)

    def _stream(self, messages: list[dict], max_tokens: int | None = None,
                use_tools: bool = True) -> Iterator[str]:
        if self.provider == "ollama":
            return self._stream_ollama(messages, max_tokens, use_tools)
        return self._stream_openai(messages, max_tokens, use_tools)

    def _stream_openai(self, messages: list[dict], max_tokens: int | None = None,
                       use_tools: bool = True) -> Iterator[str]:
        """OpenAI-style servers (KoboldCpp, LM Studio, llama.cpp). Tools go out in the OpenAI format;
        a server that refuses them gets the same request without tools, and tools stay off after that."""
        if self._openai is None:
            from openai import OpenAI
            self._openai = OpenAI(base_url=self.base_url, api_key=self.api_key)
        kwargs = dict(model=self.model, messages=messages, temperature=self.temperature,
                      max_tokens=max_tokens or self.max_tokens, stream=True)
        send_tools = self.tools is not None and use_tools and self._openai_tools_ok
        if send_tools:
            kwargs["tools"] = self.tools.schemas()
        try:
            stream = self._openai.chat.completions.create(**kwargs)
        except Exception as e:
            status = getattr(e, "status_code", None)
            if not send_tools or status not in (400, 404, 415, 422, 500, 501):
                raise
            # This server doesn't take tools. Carry on without them rather than failing every message.
            self._openai_tools_ok = False
            print(f"[brain] this LLM server refused tools ({status}), so timers, apps and the rest are off "
                  "for this run. Ollama supports them fully.")
            kwargs.pop("tools", None)
            kwargs["messages"] = _without_tool_turns(messages)
            stream = self._openai.chat.completions.create(**kwargs)
        self.last_stats = {}
        calls: dict[int, dict] = {}
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            content = getattr(delta, "content", None)
            if content:
                yield content
            for tc in getattr(delta, "tool_calls", None) or []:
                slot = calls.setdefault(getattr(tc, "index", 0) or 0, {"id": "", "name": "", "args": ""})
                if getattr(tc, "id", None):
                    slot["id"] = tc.id
                fn = getattr(tc, "function", None)
                if fn is not None:
                    if getattr(fn, "name", None):
                        slot["name"] += fn.name
                    if getattr(fn, "arguments", None):
                        slot["args"] += fn.arguments
        for i in sorted(calls):
            c = calls[i]
            if not c["name"]:
                continue
            try:
                args = json.loads(c["args"]) if c["args"].strip() else {}
            except json.JSONDecodeError:
                args = {}
            self._tool_calls.append({"id": c["id"] or f"call_{i}",
                                     "function": {"name": c["name"], "arguments": args,
                                                  "raw": c["args"] or "{}"}})

def _ollama_stats(d: dict) -> dict:
    """Turns Ollama's nanosecond counters into readable numbers."""
    ns = 1e9
    stats = {
        "load_s": d.get("load_duration", 0) / ns,
        "prompt_tokens": d.get("prompt_eval_count", 0),
        "prompt_s": d.get("prompt_eval_duration", 0) / ns,
        "gen_tokens": d.get("eval_count", 0),
        "gen_s": d.get("eval_duration", 0) / ns,
    }
    stats["gen_tps"] = stats["gen_tokens"] / stats["gen_s"] if stats["gen_s"] else 0.0
    return stats


def format_stats(s: dict) -> str:
    if not s:
        return ""
    parts = []
    if s.get("load_s", 0) > 0.5:
        parts.append(f"load {s['load_s']:.1f}s")
    parts.append(f"read {s['prompt_tokens']} tok in {s['prompt_s']:.2f}s")
    parts.append(f"wrote {s['gen_tokens']} tok @ {s['gen_tps']:.0f}/s")
    return "brain: " + " | ".join(parts)
