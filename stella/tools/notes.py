"""Search and read his notes (Obsidian vault or any markdown folder). Read-only.

Only offered to the LLM when at least one knowledge source is set up in config.local.yaml.
"""

from __future__ import annotations

import re

from . import tool

SNIPPET = 450
READ_LIMIT = 4000


def _clean(text: str) -> str:
    text = re.sub(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]*))?\]\]", lambda m: m.group(2) or m.group(1), text)
    return re.sub(r"\s+", " ", text).strip()


def _where(note) -> str:
    return f"{note.folder}/{note.title}" if note.folder else note.title


@tool(
    "search_notes",
    "Search his personal notes (his Obsidian vault) for anything he saved, wrote down, or researched. "
    "Use when he asks about his notes, his vault, something he saved, or anything personal you'd only "
    "know from his notes. Returns the most relevant sections with each note's name.",
    {"query": {"type": "string", "description": "What to look for, in a few keywords"}},
    required=["query"],
)
def search_notes(ctx, query: str) -> str:
    kb = ctx.knowledge
    if not kb:
        return "error: no notes are connected (add a knowledge source in config.local.yaml)"
    hits = kb.search(query, k=5)
    if not hits:
        return f"No notes matched '{query}'."
    lines = []
    for i, (chunk, _) in enumerate(hits, 1):
        snippet = _clean(chunk.text)
        if len(snippet) > SNIPPET:
            snippet = snippet[:SNIPPET].rsplit(" ", 1)[0] + "..."
        lines.append(f"[{i}] Note \"{_where(chunk.note)}\": {snippet}")
    return "\n".join(lines) + "\n(Say which note the answer came from. Use read_note for a whole note.)"


@tool(
    "read_note",
    "Read one of his notes in full, by its name (as shown in search_notes results).",
    {"title": {"type": "string", "description": "The note's name"}},
    required=["title"],
)
def read_note(ctx, title: str) -> str:
    kb = ctx.knowledge
    if not kb:
        return "error: no notes are connected (add a knowledge source in config.local.yaml)"
    note = kb.find_note(title.split("/")[-1])
    if note is None:
        return f"error: no note called '{title}'. Try search_notes first."
    body = note.body.strip()
    if len(body) > READ_LIMIT:
        body = body[:READ_LIMIT].rsplit("\n", 1)[0] + "\n[...note continues, trimmed...]"
    links = f"\nLinks to: {', '.join(sorted(set(note.links))[:15])}" if note.links else ""
    return f"Note \"{_where(note)}\":\n{body}{links}"
