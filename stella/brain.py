"""Stella's brain: talks to a local LLM server.

Two ways to talk to it:
- "ollama": Ollama's native API. Lets us hard-disable Qwen3's hidden "thinking", keep the
  model loaded in VRAM between messages, and read real speed stats. Default for Ollama.
- "openai": the OpenAI-compatible API. Works with KoboldCpp, LM Studio, llama.cpp server,
  vLLM, and Ollama too. Swap servers by changing `llm.base_url` in config.yaml.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterator

import httpx

from .config import ROOT
from .style import StyleTracker, dedupe_history, drop_repeats, scrub
from .text import ThinkFilter

MAX_TOOL_ROUNDS = 3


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

    def _messages(self, user_text: str, nudge: str = "") -> list[dict]:
        recent = self.history[-self.history_turns * 2:]
        if self.tools is not None and "get_time" in self.tools.tools:
            # She looks the time up with a tool when asked. Tagging every message with the time
            # made a small model think every question was about the time.
            latest = {"role": "user", "content": user_text}
        else:
            # No tools: the time rides along on the newest message only, so the cached prefix
            # (system prompt + older turns) never changes.
            now = datetime.now().strftime("%I:%M %p").lstrip("0")
            latest = {"role": "user", "content": f"{user_text}\n\n[current time: {now}]"}
        # A per-reply note about what she's been overusing goes right before his message, so the
        # cached part of the conversation (system prompt + older turns) never changes.
        note = self.style.note(recent, user_text) if self.style else ""
        if nudge:
            note = (note + " " + nudge).strip()
        tail = [{"role": "system", "content": note}] if note else []
        return [{"role": "system", "content": self._system_prompt()}] + dedupe_history(recent) + tail + [latest]

    # ------------------------------------------------------------------ public

    def stream_reply(self, user_text: str, nudge: str = "") -> Iterator[str]:
        """Yields Stella's reply piece by piece as the model generates it.

        If the model asks to use a tool, the tool runs, its result goes back to the model, and the
        model continues; everything it says along the way is streamed out as one reply.
        """
        messages = self._messages(user_text, nudge)
        self.last_tool_calls = []
        if self.tools is not None and not nudge:   # a retry is the same turn, not a new one
            self.tools.ctx.last_user_text = user_text
            self.tools.ctx.turn += 1
        reply: list[str] = []

        for _ in range(MAX_TOOL_ROUNDS + 1):
            self._tool_calls = []
            stream = self._stream_ollama(messages) if self.provider == "ollama" else self._stream_openai(messages)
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

            if not self._tool_calls or self.tools is None:
                break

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
                messages.append({"role": "tool", "tool_name": name, "content": result})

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
        if self.provider == "ollama":
            for _ in self._stream_ollama(messages, max_tokens=1):
                pass
        else:
            for _ in self._stream_openai(messages, max_tokens=1):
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
                    data = json.loads(line)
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

    def _stream_openai(self, messages: list[dict], max_tokens: int | None = None) -> Iterator[str]:
        if self._openai is None:
            from openai import OpenAI
            self._openai = OpenAI(base_url=self.base_url, api_key=self.api_key)
        stream = self._openai.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            stream=True,
        )
        self.last_stats = {}
        for chunk in stream:
            if chunk.choices:
                content = chunk.choices[0].delta.content
                if content:
                    yield content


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
