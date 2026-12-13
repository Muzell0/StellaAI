"""Search and read his notes (Obsidian vault or any markdown folder). Read-only.

Only offered to the LLM when at least one knowledge source (or the watch folder) is set up in
config.local.yaml. recent_docs only shows up when the watch folder is on.
"""

from __future__ import annotations

import re
import time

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
    "Search his personal notes (his Obsidian vault, and documents he dropped in his watch folder) for anything "
    "he saved, wrote down, or researched. "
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


def _ago(mtime: float) -> str:
    mins = max(0, int((time.time() - mtime) // 60))
    if mins < 2:
        return "just now"
    if mins < 60:
        return f"{mins} minutes ago"
    hours = mins // 60
    if hours < 48:
        return f"{hours} hour{'s' if hours != 1 else ''} ago"
    return f"{hours // 24} days ago"


@tool(
    "recent_docs",
    "List the documents most recently dropped into his watch folder (newest first), so you can say what "
    "you've learned lately or find the one he just added. Use read_note to read one.",
    {"count": {"type": "integer", "description": "How many to list (default 5)"}},
    group="notes",
)
def recent_docs(ctx, count: int = 5) -> str:
    kb = ctx.knowledge
    if not kb or getattr(kb, "watch", None) is None:
        return "error: no watch folder is set up (knowledge.watch_folder in config.local.yaml)"
    docs = kb.watched_notes()
    if not docs:
        return "The watch folder is empty."
    count = max(1, min(int(count or 5), 20))
    lines = [f"- \"{_where(n)}\" ({n.rel.rsplit('.', 1)[-1]}, added or changed {_ago(n.mtime)})" for n in docs[:count]]
    more = f"\n(and {len(docs) - count} more)" if len(docs) > count else ""
    return f"Newest in his watch folder ({kb.watch[0]}):\n" + "\n".join(lines) + more
