"""Stella's brain: talks to a local LLM server through the OpenAI-compatible API.

Works with Ollama, KoboldCpp, LM Studio, llama.cpp server, vLLM... anything that speaks
the OpenAI chat format. Swap servers by changing `llm.base_url` in config.yaml.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterator

from openai import OpenAI

from .config import ROOT
from .text import ThinkFilter


class Brain:
    def __init__(self, llm_cfg: dict, assistant_cfg: dict) -> None:
        self.client = OpenAI(
            base_url=llm_cfg.get("base_url", "http://localhost:11434/v1"),
            api_key=llm_cfg.get("api_key", "local"),
        )
        self.model = llm_cfg.get("model", "qwen3:8b")
        self.temperature = float(llm_cfg.get("temperature", 0.7))
        self.max_tokens = int(llm_cfg.get("max_tokens", 400))
        self.history_turns = int(llm_cfg.get("history_turns", 12))
        self.disable_thinking = bool(llm_cfg.get("disable_thinking", False))

        self.name = assistant_cfg.get("name", "Stella")
        self.user_name = assistant_cfg.get("user_name", "boss")
        prompt_file = Path(assistant_cfg.get("system_prompt_file", "prompts/stella_system.md"))
        if not prompt_file.is_absolute():
            prompt_file = ROOT / prompt_file
        self.prompt_template = prompt_file.read_text(encoding="utf-8")

        self.history: list[dict] = []

    def _system_prompt(self) -> str:
        now = datetime.now().strftime("%A, %B %d, %Y, %I:%M %p")
        prompt = self.prompt_template.format(name=self.name, user_name=self.user_name, now=now)
        if self.disable_thinking:
            prompt += "\n/no_think"  # Qwen3 soft switch: answer directly, skip reasoning
        return prompt

    def stream_reply(self, user_text: str) -> Iterator[str]:
        """Yields Stella's reply piece by piece as the model generates it."""
        self.history.append({"role": "user", "content": user_text})
        recent = self.history[-self.history_turns * 2:]
        messages = [{"role": "system", "content": self._system_prompt()}] + recent

        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )

        think = ThinkFilter()
        reply: list[str] = []
        try:
            for chunk in stream:
                if not chunk.choices:
                    continue
                piece = think.feed(chunk.choices[0].delta.content or "")
                if piece:
                    reply.append(piece)
                    yield piece
            tail = think.flush()
            if tail:
                reply.append(tail)
                yield tail
        finally:
            full = "".join(reply).strip()
            if full:
                self.history.append({"role": "assistant", "content": full})
            else:
                self.history.pop()  # don't leave a dangling user message if nothing came back

    def reset(self) -> None:
        self.history.clear()
