"""Stella's memory.

Two parts:

1. Conversation log (always on, private). Every exchange is written to conversations/ in her data folder:
   - YYYY-MM-DD.md     readable transcripts she can search later ("what did I say about the NAS?")
   - YYYY-MM-DD.jsonl  the same turns, so a restart within a few hours picks up where you left off
   Her data folder (stella/paths.py) is never in git: this never leaves your computer.

2. Vault saves (optional). She can turn something worth keeping into a new note in your vault.
   She only ever CREATES notes, and only inside her own folder (Stella/ by default). She never
   edits, moves, or deletes any of your notes. Modes (memory.vault_saves in config):
   - ask:  she proposes it and saves only after you say yes (checked in code, not just the prompt)
   - auto: she decides herself and tells you she saved it
   - off:  she never writes to your vault

3. Facts about you (optional, on by default). "Remember that I lift on Mondays" becomes one line in
   facts.md, and every line there goes into her prompt, so she just knows it from then on.
   It's a plain list you can edit by hand. Capped (memory.max_facts) so it never crowds out the
   conversation. Like everything in her data folder, it never leaves your computer.
"""

from __future__ import annotations

from stella import busy

import json
import os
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

    @busy.marks_saving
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

    def turns_since(self, start: float, end: float | None = None) -> list[dict]:
        """Every exchange logged between start and end (timestamps), oldest first. Reads the day files
        that can hold them, so a chat that runs past midnight comes back whole."""
        end = time.time() if end is None else end
        first = datetime.fromtimestamp(start).strftime("%Y-%m-%d")
        out = []
        for f in sorted(self.folder.glob("*.jsonl")):
            if f.stem < first:
                continue
            try:
                lines = f.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in lines:
                try:
                    t = json.loads(line) if line.strip() else None
                except json.JSONDecodeError:
                    continue
                if t and start <= float(t.get("t", 0)) <= end:
                    out.append(t)
        out.sort(key=lambda t: t.get("t", 0))
        return out

    def session(self, gap_hours: float = 2.0, now: float | None = None) -> list[dict]:
        """This sitting: the latest run of exchanges with no break longer than gap_hours between them
        (so tonight's chat, not this morning's). Empty if the last one was more than gap_hours ago."""
        now = time.time() if now is None else now
        turns = self.turns_since(now - 36 * 3600, now)
        gap = gap_hours * 3600
        if not turns or now - float(turns[-1].get("t", 0)) > gap:
            return []
        start = len(turns) - 1
        while start > 0 and float(turns[start].get("t", 0)) - float(turns[start - 1].get("t", 0)) <= gap:
            start -= 1
        return turns[start:]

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

    @busy.marks_saving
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

    def saved_since(self, start: float) -> bool:
        """Has she saved a note in her folder since `start` (a timestamp)? Looks at the files, so it
        still knows after a restart. Her hub note doesn't count (it changes with every save)."""
        try:
            notes = [p for p in self.dir.glob("*.md") if p.stem != self.hub_name]
        except OSError:
            return False
        for p in notes:
            try:
                if p.stat().st_mtime >= start:
                    return True
            except OSError:
                continue
        return False

    def _add_to_hub(self, stem: str) -> None:
        hub = self.dir / f"{self.hub_name}.md"
        if not hub.exists():
            hub.write_text(f"# {self.hub_name}\n\nPart of [[Home]].\n\nThings Stella saved from our "
                           f"conversations. She only writes in this folder.\n\n## Saved\n", encoding="utf-8")
        with hub.open("a", encoding="utf-8") as f:
            f.write(f"- [[{stem}]]\n")


# ---------------------------------------------------------------------------- facts about him

FACT_CHARS = 160           # one fact is a sentence, not a note (notes go to the vault)
PROMPT_CHARS = 4000        # hard ceiling on what facts can add to her prompt (~1,000 tokens)
_FACT_LINE = re.compile(r"^\s*[-*]\s+(.+?)\s*$")
_FILLER = {"that", "the", "a", "an", "my", "i", "he", "his", "is", "are", "am", "about", "to", "on", "of", "in",
           "and", "fact", "thing", "one", "remember", "forget", "me"}


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _stem(w: str) -> str:
    """Rough word root, so "lifting", "lifts" and "lift" all match."""
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _stems(text: str) -> set[str]:
    return {_stem(w) for w in _key(text).split() if w not in _FILLER}


def clean_fact(text: str) -> str:
    t = re.sub(r"\s+", " ", str(text or "")).strip().lstrip("-* ").strip()
    t = re.sub(r"^(please\s+)?(remember|note)\s+(that\s+)?", "", t, flags=re.I)
    t = re.sub(r"^that\s+", "", t, flags=re.I).strip()
    if t and t[0].islower():
        t = t[0].upper() + t[1:]
    if t and t[-1] not in ".!?":
        t += "."
    return t


class FactStore:
    """Short facts about him, one per line in a markdown file (facts.md in her data folder).

    The file is the source of truth: she re-reads it whenever it changes, so editing it by hand
    works, even while she's running."""

    HEADER = ("# What Stella remembers about you\n\n"
              "One fact per line, each starting with \"- \". Edit or delete lines any time; she picks up\n"
              "changes on her next reply. This file stays on your computer (her data folder is never pushed).\n\n")

    def __init__(self, path: Path, max_facts: int = 40) -> None:
        self.path = Path(path)
        self.max_facts = max(1, int(max_facts or 40))
        self._facts: list[str] = []
        self._stamp: tuple[float, int] | None = None

    # -- reading and writing the file

    def all(self) -> list[str]:
        try:
            st = self.path.stat()
            stamp = (st.st_mtime, st.st_size)
        except OSError:
            self._facts, self._stamp = [], None
            return []
        if stamp != self._stamp:
            try:
                lines = self.path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError) as e:
                print(f"[memory] couldn't read {self.path}: {e}")
                return list(self._facts)
            self._facts = [m.group(1) for m in map(_FACT_LINE.match, lines) if m and m.group(1).strip()]
            self._stamp = stamp
        return list(self._facts)

    @busy.marks_saving
    def _write(self, facts: list[str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(self.HEADER + "".join(f"- {f}\n" for f in facts), encoding="utf-8")
        os.replace(tmp, self.path)   # all or nothing: a crash mid-write never loses the list
        self._facts, self._stamp = list(facts), None

    # -- what the tools do

    def find(self, which: str) -> list[str]:
        """The facts that best match a description ("the gym one", "Mondays"). Several if it's a tie."""
        facts = self.all()
        k = _key(which)
        exact = [f for f in facts if k and k in _key(f)]
        if exact:
            return exact
        want = _stems(which)
        if not want:
            return []
        scored = [(len(want & _stems(f)), f) for f in facts]
        best = max((s for s, _ in scored), default=0)
        return [f for s, f in scored if s == best] if best else []

    def add(self, fact: str, replaces: str = "") -> str:
        fact = clean_fact(fact)
        if len(fact) < 3:
            raise ValueError("there's no fact to remember")
        if len(fact) > FACT_CHARS:
            raise ValueError(f"that's too long for a fact (keep it to one short sentence, under {FACT_CHARS} "
                             "characters). Longer things belong in a vault note")
        facts = self.all()
        dropped = ""
        if replaces:
            old = self.find(replaces)
            if len(old) == 1:
                facts.remove(old[0])
                dropped = old[0]
        if any(_key(f) == _key(fact) for f in facts):
            if dropped:
                self._write(facts)
            return "already"
        if len(facts) >= self.max_facts:
            raise ValueError(f"your memory of him is full ({self.max_facts} facts). Tell him, and ask which one "
                             "to forget first")
        if sum(len(f) + 3 for f in facts) + len(fact) > PROMPT_CHARS:
            raise ValueError("your memory of him is full. Tell him, and ask which fact to forget first")
        facts.append(fact)
        self._write(facts)
        return dropped or "added"

    def forget(self, which: str) -> list[str]:
        """Removes the fact that matches. 'all' clears the list (a copy is kept in facts.bak.md)."""
        facts = self.all()
        if _key(which) in ("all", "everything", "all of them", "all facts", "everything about me"):
            if facts:
                bak = self.path.with_name(self.path.stem + ".bak.md")
                bak.write_text(self.HEADER + "".join(f"- {f}\n" for f in facts), encoding="utf-8")
                self._write([])
            return facts
        hits = self.find(which)
        if len(hits) != 1:
            raise LookupError(hits)
        facts.remove(hits[0])
        self._write(facts)
        return hits

    def prompt_block(self, user: str = "him") -> str:
        """The compact list that goes into her system prompt (empty if there's nothing)."""
        facts, out, used = self.all(), [], 0
        for f in facts[: self.max_facts]:
            f = f[:FACT_CHARS]
            if used + len(f) + 3 > PROMPT_CHARS:
                break
            out.append(f"- {f}")
            used += len(f) + 3
        if not out:
            return ""
        return (f"Things {user} asked you to remember (true unless he tells you otherwise; use them when they "
                "fit, never recite the list):\n" + "\n".join(out))


# ---------------------------------------------------------------------------- the bundle tools use

class Memory:
    def __init__(self, log: ConversationLog | None, writer: VaultWriter | None, mode: str = "ask",
                 facts: FactStore | None = None, session_gap_hours: float = 2.0) -> None:
        self.log = log
        self.session_gap_hours = float(session_gap_hours) if session_gap_hours and float(session_gap_hours) > 0 else 2.0
        self.writer = writer
        self.facts = facts
        self.mode = mode if mode in MODES else "ask"
        if writer is None:
            self.mode = "off"
        self.pending: tuple[str, str, list] | None = None   # ask mode: the note waiting for a yes
        self.pending_turn = -99                               # ...valid only for his very next message
        self.saved_at: list[float] = []                       # when she saved notes while running

    def note_saved(self, when: float | None = None) -> None:
        self.saved_at.append(time.time() if when is None else when)

    def saved_since(self, start: float) -> bool:
        """Did anything get saved to the vault since `start`? (This run, or a note file that new.)"""
        if any(t >= start for t in self.saved_at):
            return True
        return self.writer is not None and self.writer.saved_since(start)

    def hidden_tools(self) -> set[str]:
        hide = set()
        if self.log is None:
            hide |= {"search_conversations", "review_chat"}
        if self.facts is None:
            hide |= {"remember_fact", "forget_fact", "list_facts"}
        if self.mode == "off":
            hide |= {"save_to_vault", "confirm_vault_save"}
        elif self.mode == "auto":
            hide.add("confirm_vault_save")
        return hide

    def describe(self) -> str:
        if self.mode == "off" or self.writer is None:
            return "read-only"
        return f"saves to {self.writer.folder_name}/, {'asks first' if self.mode == 'ask' else 'on her own'}"
