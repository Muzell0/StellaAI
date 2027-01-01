"""Saying goodbye after a long chat: before she shuts down, she offers to save it to his vault as a note.

She only offers when all of these are true:
- vault saves are on (memory.vault_saves is ask or auto, and there's a vault to write to)
- the conversation log is on (memory.conversations), since that's what she writes the note from
- this sitting (a break over memory.session_gap_hours starts a new one) has at least
  memory.goodbye_offer_turns exchanges (6 by default; 0 turns the offer off)
- nothing was saved to the vault yet this sitting (he already saved what mattered)

ask mode: she asks one short question and waits memory.goodbye_answer_seconds for an answer, spoken or
typed. Only a clear yes saves (the same yes check as every other vault save). A no, silence, anything
unclear, or a second goodbye: she just signs off.
auto mode: no question. She saves it and tells him.

Shutting down always wins: if the brain or the save fails, she says so in one line and signs off anyway.
Ctrl+C skips all of it.
"""

from __future__ import annotations

import re
import time
from types import SimpleNamespace
from typing import Callable

from .core import is_exit
from .memory import is_yes

DEFAULT_TURNS = 6
DEFAULT_ANSWER_SECONDS = 10.0
NOTE_TOKENS = 700          # room for a proper note (her normal replies are capped much shorter)
TAGS = ["chat-recap"]
DEFAULT_TITLE = "Chat recap"

NOTE_PROMPT = (
    "You turn a chat log into a short, tidy Obsidian note for {user}. On the first line write 'Title: ' and "
    "then a few words (under 8) naming the main topics. After that, the note in markdown: short bullet points "
    "under a few small headings (like Decisions, Plans, Ideas, Follow ups; only the ones that fit). Write it in "
    "his words, plainly, talking about the topics, not about the chat. Skip greetings and small talk. Don't add "
    "anything that isn't in the log. Never use em dashes."
)


def when_word(hour: int) -> str:
    """'tonight' in the evening and overnight, 'today' otherwise."""
    return "tonight" if hour >= 17 or hour < 5 else "today"


def parse_note(text: str) -> tuple[str, str]:
    """The brain's answer as (title, body). A 'Title:' line or a top heading becomes the title."""
    text = re.sub(r"[ \t]*\u2014[ \t]*|[ \t]+\u2013[ \t]+", ", ", text or "")   # no long dashes in his vault
    text = text.replace("\u2014", ", ").replace("\u2013", "-")                  # (a range keeps a plain hyphen)
    lines = text.strip().splitlines()
    title = ""
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines:
        first = lines[0].strip()
        m = re.match(r"^[#*\s]*title\s*:\s*(.+)$", first, re.I) or re.match(r"^#\s+(.+)$", first)
        if m:
            title = m.group(1).strip(" *#")
            lines.pop(0)
    body = "\n".join(lines).strip()
    if not body:
        raise ValueError("the brain wrote an empty note")
    return (title or DEFAULT_TITLE), body


class Farewell:
    """The offer to save the chat when he says goodbye. One per run; Stella.sign_off() calls run()."""

    def __init__(self, memory, brain, turns: int = DEFAULT_TURNS,
                 answer_seconds: float = DEFAULT_ANSWER_SECONDS, clock: Callable[[], float] = time.time) -> None:
        self.memory = memory
        self.brain = brain
        self.turns = max(0, int(turns))
        self.answer_seconds = answer_seconds if answer_seconds and answer_seconds > 0 else DEFAULT_ANSWER_SECONDS
        self.clock = clock

    @classmethod
    def from_config(cls, cfg: dict, memory, brain) -> "Farewell":
        mcfg = cfg.get("memory", {}) or {}
        try:
            turns = int(mcfg.get("goodbye_offer_turns", DEFAULT_TURNS) or 0)
        except (TypeError, ValueError):
            turns = DEFAULT_TURNS
        try:
            seconds = float(mcfg.get("goodbye_answer_seconds", DEFAULT_ANSWER_SECONDS) or DEFAULT_ANSWER_SECONDS)
        except (TypeError, ValueError):
            seconds = DEFAULT_ANSWER_SECONDS
        return cls(memory, brain, turns=turns, answer_seconds=seconds)

    # ------------------------------------------------------------------ deciding

    def sitting(self) -> list[dict]:
        """This sitting's exchanges if she should offer to save them, otherwise []."""
        mem = self.memory
        if (self.turns <= 0 or mem is None or getattr(mem, "writer", None) is None
                or getattr(mem, "mode", "off") == "off" or getattr(mem, "log", None) is None):
            return []
        turns = mem.log.session(getattr(mem, "session_gap_hours", 2.0), now=self.clock())
        if len(turns) < self.turns:
            return []
        if mem.saved_since(float(turns[0].get("t", 0))):
            return []
        return turns

    def should_offer(self) -> bool:
        return bool(self.sitting())

    @staticmethod
    def judge(answer: str | None, name: str = "") -> str:
        """His answer to "want me to save it?": 'yes', 'exit' (a second goodbye), 'timeout' or 'no'.
        Anything that isn't a clear yes counts as no."""
        if answer is None or not str(answer).strip():
            return "timeout"
        if is_exit(answer, name):
            return "exit"
        return "yes" if is_yes(answer) else "no"

    # ------------------------------------------------------------------ saving

    def write_note(self) -> tuple[str, str]:
        """The brain writes this sitting up as a note. Returns (title, body)."""
        from .tools.memory import review_chat

        log = review_chat(SimpleNamespace(memory=self.memory), "session")
        if log.startswith("error") or log.startswith("Nothing in the log"):
            raise RuntimeError(log)
        user = str(getattr(self.brain, "user_name", "") or "him")
        return parse_note(self.brain.complete(NOTE_PROMPT.format(user=user), log, max_tokens=NOTE_TOKENS))

    def save(self) -> str:
        """Writes the note and saves it in her vault folder. Returns the note's title."""
        title, body = self.write_note()
        path = self.memory.writer.save(title, body, TAGS)
        self.memory.note_saved(self.clock())
        self.memory.pending = None        # an older offer is moot now
        print(f"[goodbye] saved the chat as {self.memory.writer.folder_name}/{path.stem}")
        return title

    # ------------------------------------------------------------------ the whole thing

    def run(self, st, ask: Callable[[float], "str | None"]) -> str:
        """Offer (or in auto mode, just do) the save. `ask(seconds)` returns his answer, or None if he
        didn't say anything. Returns what happened: skipped, saved, yes/no/timeout/exit, or failed.
        Never raises an error, so shutting down always goes ahead (Ctrl+C still gets through)."""
        saving = False
        try:
            if not self.sitting():
                return "skipped"
            when = when_word(time.localtime(self.clock()).tm_hour)
            if self.memory.mode == "auto":
                st.say_line(f"Before I go, I'm saving {when}'s chat to your vault.")
            else:
                st.say_line(f"Before I go, want me to save {when}'s chat to your vault?")
                verdict = self.judge(ask(self.answer_seconds), getattr(st, "name", ""))
                if verdict != "yes":
                    print(f"[goodbye] not saving ({'no answer' if verdict == 'timeout' else verdict})")
                    return verdict
                st.say_line("One sec, writing it up.")
            saving = True
            title = self.save()
            st.say_line(f"Done, it's in your vault as {title}.")
            return "saved"
        except Exception as e:
            print(f"[goodbye] couldn't {'save the chat' if saving else 'offer to save the chat'}: {e}")
            if saving:
                try:
                    st.say_line("I couldn't save it, sorry. It's still in my log.")
                except Exception:
                    pass
            return "failed"
