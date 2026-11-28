"""Stella's memory.

Two parts:

1. Conversation log (always on, private). Every exchange is written to data/conversations/:
   - YYYY-MM-DD.md     readable transcripts she can search later ("what did I say about the NAS?")
   - YYYY-MM-DD.jsonl  the same turns, so a restart within a few hours picks up where you left off
   data/ is gitignored: this never leaves your computer.

2. Vault saves (optional). She can turn something worth keeping into a new note in your vault.
   She only ever CREATES notes, and only inside her own folder (Stella/ by default). She never
   edits, moves, or deletes any of your notes. Modes (memory.vault_saves in config):
   - ask:  she proposes it and saves only after you say yes (checked in code, not just the prompt)
   - auto: she decides herself and tells you she saved it
   - off:  she never writes to your vault
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path

from .knowledge import KnowledgeBase

MODES = ("ask", "auto", "off")

_YES = re.compile(r"\b(yes|yeah|yea|yep|yup|sure|ok|okay|do it|save it|go ahead|go for it|please|absolutely|"
                  r"definitely|push it|of course|why not|sounds good)\b", re.I)
_NO = re.compile(r"\b(no|nah|nope|don'?t|do not|not now|never ?mind|cancel|skip)\b", re.I)
# He asked for the save himself ("save that", "put this in my vault"): no need to ask again.
_SAVE_REQUEST = re.compile(r"\b(save|remember|note (that|this|it)|write (that|this|it) down|vault|push (that|this|it))\b", re.I)


def is_yes(text: str) -> bool:
    return bool(_YES.search(text or "")) and not _NO.search(text or "")


def asked_to_save(text: str) -> bool:
    return bool(_SAVE_REQUEST.search(text or "")) and not _NO.search(text or "")


# ---------------------------------------------------------------------------- conversation log

class ConversationLog:
    def __init__(self, folder: Path, user: str = "You", name: str = "Stella") -> None:
        self.folder = Path(folder)
        self.user, self.name = user or "You", name
        self.folder.mkdir(parents=True, exist_ok=True)
        self.search_index = KnowledgeBase([{"name": "conversations", "path": str(self.folder)}])

    def add(self, user_text: str, reply: str, tools: list | None = None, when: float | None = None) -> None:
        when = time.time() if when is None else when
        dt = datetime.fromtimestamp(when)
        day = dt.strftime("%Y-%m-%d")
        clock = dt.strftime("%I:%M %p").lstrip("0")
        md = self.folder / f"{day}.md"
        new = not md.exists()
        used = ", ".join(t["name"] if isinstance(t, dict) else str(t[0]) for t in (tools or []))
        with md.open("a", encoding="utf-8") as f:
            if new:
                f.write(f"# Conversations {dt.strftime('%A, %B %d, %Y').replace(' 0', ' ')}\n\n")
            f.write(f"## {clock}\n**{self.user}:** {user_text.strip()}\n\n**{self.name}:** {reply.strip()}\n")
            if used:
                f.write(f"\n_(used: {used})_\n")
            f.write("\n")
        with (self.folder / f"{day}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": when, "user": user_text, "reply": reply}) + "\n")

    def recent(self, max_turns: int, max_age_hours: float) -> list[dict]:
        """The last few exchanges, if the most recent one was within max_age_hours. For resuming."""
        files = sorted(self.folder.glob("*.jsonl"))[-2:]
        turns = []
        for f in files:
            try:
                for line in f.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        turns.append(json.loads(line))
            except (OSError, json.JSONDecodeError):
                continue
        if not turns or time.time() - turns[-1].get("t", 0) > max_age_hours * 3600:
            return []
        out = []
        for t in turns[-max_turns:]:
            out.append({"role": "user", "content": t.get("user", "")})
            out.append({"role": "assistant", "content": t.get("reply", "")})
        return out

    def search(self, query: str, k: int = 5):
        return self.search_index.search(query, k=k)


# ---------------------------------------------------------------------------- vault writer

_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f#^\[\]]')


def safe_title(title: str) -> str:
    t = _BAD_CHARS.sub(" ", title or "").strip(" .")
    t = re.sub(r"\s+", " ", t)
    return (t[:80].rstrip(" .") or "Note from Stella")


class VaultWriter:
    """Creates new notes in one folder of one vault. Never touches anything else."""

    def __init__(self, vault_root: Path, folder: str = "Stella", hub: str = "Stella") -> None:
        self.root = Path(vault_root).resolve()
        if not self.root.is_dir():   # never invent a vault somewhere: the folder has to exist already
            raise ValueError(f"the vault folder doesn't exist: {self.root}")
        name = _BAD_CHARS.sub(" ", folder or "").strip(" .") or "Stella"
        self.dir = (self.root / name).resolve()
        if self.root not in self.dir.parents:
            raise ValueError("memory.vault_folder must be a folder inside the vault")
        self.hub_name = safe_title(hub)
        self.folder_name = self.dir.name

    def save(self, title: str, content: str, tags: list[str] | None = None, when: float | None = None) -> Path:
        dt = datetime.fromtimestamp(time.time() if when is None else when)
        day = dt.strftime("%Y-%m-%d")
        self.dir.mkdir(exist_ok=True)   # just her folder, inside a vault that already exists
        base = f"{day} {safe_title(title)}"
        path, n = self.dir / f"{base}.md", 2
        while path.exists():                       # never overwrite
            path, n = self.dir / f"{base} {n}.md", n + 1
        if path.resolve().parent != self.dir:      # belt and braces: stay in her folder
            raise ValueError("refusing to write outside the Stella folder")
        clean_tags = ["stella"] + [re.sub(r"[^\w-]", "", str(t).lower().replace(" ", "-")) for t in (tags or [])]
        clean_tags = list(dict.fromkeys(t for t in clean_tags if t))
        body = (content or "").strip()
        body = re.sub(r"\A---.*?---\s*", "", body, flags=re.S)          # no frontmatter from the model
        body = re.sub(r"\A#\s+.*\n+", "", body)                         # we write the title ourselves
        text = (f"---\ncreated: {day}\ntype: stella-note\nsource: stella\ntags: [{', '.join(clean_tags)}]\n---\n"
                f"# {safe_title(title)}\n\nPart of [[{self.hub_name}]] · saved by Stella, "
                f"{dt.strftime('%b %d, %Y %I:%M %p').replace(' 0', ' ')}\n\n{body}\n")
        path.write_text(text, encoding="utf-8")
        self._add_to_hub(path.stem)
        return path

    def _add_to_hub(self, stem: str) -> None:
        hub = self.dir / f"{self.hub_name}.md"
        if not hub.exists():
            hub.write_text(f"# {self.hub_name}\n\nPart of [[Home]].\n\nThings Stella saved from our "
                           f"conversations. She only writes in this folder.\n\n## Saved\n", encoding="utf-8")
        with hub.open("a", encoding="utf-8") as f:
            f.write(f"- [[{stem}]]\n")


# ---------------------------------------------------------------------------- the bundle tools use

class Memory:
    def __init__(self, log: ConversationLog | None, writer: VaultWriter | None, mode: str = "ask") -> None:
        self.log = log
        self.writer = writer
        self.mode = mode if mode in MODES else "ask"
        if writer is None:
            self.mode = "off"
        self.pending: tuple[str, str, list] | None = None   # ask mode: the note waiting for a yes
        self.pending_turn = -99                               # ...valid only for his very next message

    def hidden_tools(self) -> set[str]:
        hide = set()
        if self.log is None:
            hide.add("search_conversations")
        if self.mode == "off":
            hide |= {"save_to_vault", "confirm_vault_save"}
        elif self.mode == "auto":
            hide.add("confirm_vault_save")
        return hide

    def describe(self) -> str:
        if self.mode == "off" or self.writer is None:
            return "read-only"
        return f"saves to {self.writer.folder_name}/, {'asks first' if self.mode == 'ask' else 'on her own'}"
