"""Memory tools: search past conversations, and save things to his vault (her folder only).

Which of these the LLM sees depends on memory.vault_saves (ask / auto / off). In "ask" mode the
save only happens after he actually says yes: the check is here in code, not just in the prompt.
"""

from __future__ import annotations

import re
from datetime import datetime

from ..memory import asked_to_save, is_yes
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


def _do_save(mem, title, content, tags) -> str:
    try:
        path = mem.writer.save(title, content, tags)
    except Exception as e:  # disk full, permissions, a weird path...
        return f"error: couldn't save the note ({e})"
    mem.pending = None
    return (f"Saved as \"{mem.writer.folder_name}/{path.stem}\". Tell him in a few words, talking to him "
            "(\"saved it to your vault\"), not about him.")


@tool(
    "save_to_vault",
    "Save something worth keeping to his Obsidian vault as a new note: a decision, a plan, an idea, something "
    "he asked you to remember, or a summary of this conversation when he asks. Don't use it for small talk. "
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
