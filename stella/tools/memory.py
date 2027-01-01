"""Memory tools: search past conversations, save things to his vault (her folder only), and
remember short facts about him (facts.md in her data folder, which goes into her prompt).

Which of these the LLM sees depends on memory.vault_saves (ask / auto / off). In "ask" mode the
save only happens after he actually says yes: the check is here in code, not just in the prompt.
"""

from __future__ import annotations

import re
import time
from datetime import datetime

from ..memory import asked_to_save, clean_fact, is_yes
from . import tool

SNIPPET = 420


def _flat(text: str) -> str:
    text = re.sub(r"\*\*([^*]+):\*\*", r"\1:", text)
    return re.sub(r"\s+", " ", text).strip()


@tool(
    "search_conversations",
    "Search your past conversations with him (everything you two have said before, by date). Use when he "
    "refers to something you talked about earlier: 'remember when', 'what did I say about', 'last time', "
    "'yesterday we talked about'.",
    {"query": {"type": "string", "description": "What to look for, in a few keywords"}},
    required=["query"],
)
def search_conversations(ctx, query: str) -> str:
    mem = ctx.memory
    if mem is None or mem.log is None:
        return "error: conversation memory is off"
    hits = mem.log.search(query, k=5)
    if not hits:
        return f"Nothing in past conversations matched '{query}'."
    lines = []
    for i, (chunk, _) in enumerate(hits, 1):
        try:
            day = datetime.strptime(chunk.note.title, "%Y-%m-%d").strftime("%b %d").replace(" 0", " ")
        except ValueError:
            day = chunk.note.title
        text = re.sub(r"\A#.*\n", "", chunk.text).strip()
        m = re.match(r"##\s*([0-9:]+\s*[AP]M)", text)
        when = f"{day}, {m.group(1)}" if m else day
        text = _flat(re.sub(r"^##.*$", "", text, flags=re.M))
        if len(text) > SNIPPET:
            text = text[:SNIPPET].rsplit(" ", 1)[0] + "..."
        lines.append(f"[{i}] {when}: {text}")
    return "\n".join(lines)


REVIEW_CHARS = 7000      # most of the log she reads back at once (about 2,000 tokens)
TURN_CHARS = 600         # longest single message kept in the read-back


def _clip(text: str, n: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "..."


@tool(
    "review_chat",
    "Read back what you two said in this sitting (tonight's chat), today, or the last few hours, from your "
    "conversation log. Use it when he asks to sum up or save tonight's chat ('save what we talked about as a "
    "note', 'what did we cover tonight?', 'recap today'). Then answer him, or write the summary as a tidy "
    "note and call save_to_vault with it (it still asks him first when it needs to).",
    {"which": {"type": "string",
               "description": "'session' for this sitting (the default), 'today', or a number of hours like '3'"}},
)
def review_chat(ctx, which: str = "session") -> str:
    mem = ctx.memory
    if mem is None or mem.log is None:
        return "error: conversation memory is off"
    which = str(which or "session").strip().lower()
    now = time.time()
    label = "this sitting"
    if which in ("", "session", "tonight", "now", "this", "this session", "sitting", "chat"):
        turns = mem.log.session(getattr(mem, "session_gap_hours", 2.0), now=now)
    elif which in ("today", "day", "all day"):
        start = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        turns, label = mem.log.turns_since(start, now), "today"
    else:
        m = re.search(r"\d+(\.\d+)?", which)
        if not m:
            return "error: say 'session', 'today', or a number of hours"
        hours = min(max(float(m.group()), 0.1), 48.0)
        turns, label = mem.log.turns_since(now - hours * 3600, now), f"the last {hours:g} hours"
    if not turns:
        return (f"Nothing in the log for {label} yet (the current message isn't logged until you answer it). "
                "Tell him in a few words.")
    lines, used = [], 0
    for t in reversed(turns):                       # newest first while filling, so a long night keeps its end
        when = datetime.fromtimestamp(float(t.get("t", now))).strftime("%I:%M %p").lstrip("0")
        line = f"[{when}] Him: {_clip(t.get('user', ''), TURN_CHARS)} | You: {_clip(t.get('reply', ''), TURN_CHARS)}"
        if used + len(line) > REVIEW_CHARS and lines:
            break
        lines.append(line)
        used += len(line) + 1
    lines.reverse()
    cut = len(turns) - len(lines)
    head = (f"{len(turns)} exchange{'s' if len(turns) != 1 else ''} in {label}"
            + (f" (the first {cut} are left out to keep this short)" if cut else "") + ":")
    return (head + "\n" + "\n".join(lines)
            + "\n(Summarize in his words: decisions, plans, ideas, things to follow up. Skip small talk.)")


def _do_save(mem, title, content, tags) -> str:
    try:
        path = mem.writer.save(title, content, tags)
    except Exception as e:  # disk full, permissions, a weird path...
        return f"error: couldn't save the note ({e})"
    mem.pending = None
    if hasattr(mem, "note_saved"):
        mem.note_saved()
    return (f"Saved as \"{mem.writer.folder_name}/{path.stem}\". Tell him in a few words, talking to him "
            "(\"saved it to your vault\"), not about him.")


@tool(
    "save_to_vault",
    "Save something worth keeping to his Obsidian vault as a new note: a decision, a plan, an idea, something "
    "he asked you to note down, or a summary of this conversation when he asks. Don't use it for small talk, "
    "or for a one-line fact about him (that's remember_fact). "
    "Write the content as a tidy markdown note in his words (short bullet points are good). The result tells "
    "you whether you need to ask him first.",
    {
        "title": {"type": "string", "description": "Short, clear note title, like 'NAS drive plan'"},
        "content": {"type": "string", "description": "The note itself, in markdown"},
        "tags": {"type": "array", "items": {"type": "string"}, "description": "A few topic tags (optional)"},
    },
    required=["title", "content"],
)
def save_to_vault(ctx, title: str, content: str, tags: list | None = None) -> str:
    mem = ctx.memory
    if mem is None or mem.writer is None or mem.mode == "off":
        return "error: saving to his vault is turned off"
    tags = tags if isinstance(tags, list) else []
    if mem.mode == "auto" or asked_to_save(ctx.last_user_text):
        return _do_save(mem, title, content, tags)
    mem.pending = (title, content, tags)
    mem.pending_turn = ctx.turn
    return ("Not saved yet: you need his OK first. Ask him in one short, natural question, talking to him, "
            f"like \"want me to save that to your vault?\" (the note is '{title}'). Don't say it's saved. "
            "If he says yes, call confirm_vault_save.")


@tool(
    "confirm_vault_save",
    "Save the note you proposed with save_to_vault, after he said yes.",
)
def confirm_vault_save(ctx) -> str:
    mem = ctx.memory
    if mem is None or mem.writer is None or mem.mode == "off":
        return "error: saving to his vault is turned off"
    if mem.pending is None or ctx.turn - getattr(mem, "pending_turn", -99) > 1:
        mem.pending = None   # an old proposal he never answered doesn't count
        return "error: there's no note waiting to be saved. Use save_to_vault first."
    if not is_yes(ctx.last_user_text):
        return "error: he hasn't said yes. Don't save it unless he agrees."
    title, content, tags = mem.pending
    return _do_save(mem, title, content, tags)


# ---------------------------------------------------------------------------- facts about him

def _facts(ctx):
    mem = ctx.memory
    return getattr(mem, "facts", None) if mem is not None else None


@tool(
    "remember_fact",
    "Remember a short fact about him for good: a preference, a routine, a person in his life, something about "
    "his setup ('remember that I lift on Mondays'). Use it when he asks you to remember something about himself. "
    "It goes into your memory and you'll just know it from then on. Longer things (plans, ideas, notes) go to "
    "the vault instead.",
    {
        "fact": {"type": "string",
                 "description": "One short sentence about him, like 'He lifts on Mondays.' or 'His dog is Biscuit.'"},
        "replaces": {"type": "string",
                     "description": "Only if this updates something you already remember (he lifts on Tuesdays "
                                    "now): a few words from the old fact, so it gets swapped out. Otherwise empty."},
    },
    required=["fact"],
)
def remember_fact(ctx, fact: str = "", replaces: str = "") -> str:
    facts = _facts(ctx)
    if facts is None:
        return "error: remembering facts is turned off"
    try:
        result = facts.add(str(fact or ""), str(replaces or ""))
    except ValueError as e:
        return f"error: {e}"
    except OSError as e:
        return f"error: couldn't write the memory file ({e})"
    if result == "already":
        return "You already remember that. Tell him so in a few words."
    if result != "added":
        return f"Updated: you now remember '{clean_fact(fact)}' instead of '{result}'. Tell him in a few words."
    return "Remembered. Tell him in a few words, talking to him (\"got it\"), without repeating the whole fact."


@tool(
    "forget_fact",
    "Forget one fact you remember about him, when he asks ('forget that I lift on Mondays'). 'all' forgets "
    "everything, only if he clearly asked for that.",
    {"which": {"type": "string", "description": "A few words from the fact to forget, or 'all'"}},
    required=["which"],
)
def forget_fact(ctx, which: str = "") -> str:
    facts = _facts(ctx)
    if facts is None:
        return "error: remembering facts is turned off"
    if not str(which or "").strip():
        return "error: say which fact to forget"
    try:
        gone = facts.forget(str(which))
    except LookupError as e:
        hits = e.args[0] if e.args else []
        if not hits:
            return f"error: you don't remember anything matching '{which}'"
        return "error: that matches more than one fact. Ask him which: " + " / ".join(hits)
    except OSError as e:
        return f"error: couldn't write the memory file ({e})"
    if not gone:
        return "There was nothing to forget."
    if len(gone) > 1:
        return f"Forgot all {len(gone)} facts. Tell him in a few words."
    return f"Forgot: {gone[0]} Tell him in a few words."


@tool("list_facts", "List the facts you remember about him, when he asks what you know or remember about him.")
def list_facts(ctx) -> str:
    facts = _facts(ctx)
    if facts is None:
        return "error: remembering facts is turned off"
    items = facts.all()
    if not items:
        return "You don't have any facts about him saved yet."
    return (f"You remember {len(items)} thing{'s' if len(items) != 1 else ''} (sum them up naturally, don't read "
            "them like a list): " + " ".join(items))
