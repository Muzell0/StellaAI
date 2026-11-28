"""Knowledge sources: folders of notes Stella can search and read. READ-ONLY.

Plug and play: list any folders of markdown notes in config.local.yaml, like an Obsidian vault
or a plain folder of .md files. Anyone running Stella can point her at their own notes.

    knowledge:
      sources:
        - name: Angelo Vault
          path: C:\\Users\\you\\Documents\\Obsidian\\My Vault

How search works: every note is split into sections, and sections are ranked with BM25 (the
classic search-engine scoring: rare words that show up a lot in a section count the most,
with a boost for words in the note's title). No AI model or extra download needed, and it
re-reads changed notes automatically. Nothing here ever writes to your files.
"""

from __future__ import annotations

import difflib
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

SKIP_DIRS = {".obsidian", ".trash", ".git", ".github", "node_modules", ".stfolder"}
_FRONTMATTER = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n?", re.S)
_WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("""a an and are as at be but by for from has have i if in into is it its me my of on or our so
that the their them then there these they this to was we were what when where which who why will with you
your about can do does did how just not no yes all any some more most other""".split())


def tokenize(text: str) -> list[str]:
    out = []
    for w in _TOKEN.findall(text.lower()):
        if w in _STOP or len(w) < 2:
            continue
        # Light stemming so "videos" matches "video" and "prompting" matches "prompt".
        for suf in ("ing", "es", "s"):
            if len(w) > len(suf) + 3 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


@dataclass
class Note:
    source: str
    rel: str            # path inside the source, like "AI Finds/Roblox Prompting.md"
    title: str
    folder: str
    body: str
    links: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    note: Note
    text: str
    tokens: Counter
    length: int


def _split_sections(body: str, max_chars: int = 900, min_chars: int = 250) -> list[str]:
    """Split a note at headings, then long sections at blank lines. Tiny sections (like
    "## Related" with a few links) get folded into the section before them so they don't
    outrank real content."""
    raw = [p.strip() for p in re.split(r"\n(?=#{1,6}\s)", body) if p.strip()]
    parts: list[str] = []
    for p in raw:
        if parts and (len(p) < min_chars or len(parts[-1]) < min_chars) and len(parts[-1]) + len(p) <= max_chars:
            parts[-1] += "\n\n" + p
        else:
            parts.append(p)
    out = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) <= max_chars:
            out.append(part)
            continue
        buf = ""
        for para in re.split(r"\n\s*\n", part):
            if buf and len(buf) + len(para) > max_chars:
                out.append(buf.strip())
                buf = ""
            buf += para + "\n\n"
        if buf.strip():
            out.append(buf.strip())
    return out or [body.strip()]


class KnowledgeBase:
    def __init__(self, sources: list[dict] | None) -> None:
        self.sources = []
        for s in sources or []:
            path = Path(os.path.expandvars(os.path.expanduser(str(s.get("path", ""))))).resolve()
            name = s.get("name") or path.name
            self.sources.append((name, path))
        self.notes: list[Note] = []
        self.chunks: list[Chunk] = []
        self._fingerprint = None
        self._df: Counter = Counter()
        self._avg_len = 1.0

    def __bool__(self) -> bool:
        return bool(self.sources)

    # ------------------------------------------------------------------ indexing

    def _scan(self) -> list[tuple[str, Path, Path, float]]:
        files = []
        for name, root in self.sources:
            if not root.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
                for fn in filenames:
                    if fn.lower().endswith(".md"):
                        p = Path(dirpath) / fn
                        try:
                            files.append((name, root, p, p.stat().st_mtime))
                        except OSError:
                            pass
        return files

    def refresh(self) -> bool:
        """Re-index if any note was added, removed, or changed. Returns True if it re-indexed."""
        files = self._scan()
        fp = hash(tuple((str(p), m) for _, _, p, m in files))
        if fp == self._fingerprint:
            return False
        self._fingerprint = fp
        notes = []
        for name, root, p, _ in files:
            try:
                raw = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            body = _FRONTMATTER.sub("", raw, count=1)
            rel = p.relative_to(root).as_posix()
            folder = str(Path(rel).parent.as_posix())
            notes.append(Note(source=name, rel=rel, title=p.stem, folder="" if folder == "." else folder,
                              body=body, links=[m.strip() for m in _WIKILINK.findall(body)]))
        self.notes = notes
        self._build_chunks()
        return True

    def _build_chunks(self) -> None:
        chunks = []
        for n in self.notes:
            boost = tokenize(n.title) * 3 + tokenize(n.folder.replace("/", " "))
            for sec in _split_sections(n.body):
                toks = tokenize(sec) + boost
                chunks.append(Chunk(note=n, text=sec, tokens=Counter(toks), length=len(toks)))
        self.chunks = chunks
        self._df = Counter()
        for c in chunks:
            self._df.update(c.tokens.keys())
        self._avg_len = (sum(c.length for c in chunks) / len(chunks)) if chunks else 1.0

    def stats(self) -> dict:
        folders = {n.folder.split("/")[0] for n in self.notes if n.folder}
        return {"sources": [s[0] for s in self.sources], "notes": len(self.notes), "folders": len(folders)}

    # ------------------------------------------------------------------ search

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        self.refresh()
        q = tokenize(query)
        if not q or not self.chunks:
            return []
        n_docs = len(self.chunks)
        k1, b = 1.5, 0.75
        scored = []
        for c in self.chunks:
            score = 0.0
            for t in q:
                tf = c.tokens.get(t)
                if not tf:
                    continue
                idf = math.log(1 + (n_docs - self._df[t] + 0.5) / (self._df[t] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * c.length / self._avg_len))
            if score > 0:
                scored.append((c, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        # At most two sections per note, so one long note doesn't crowd out the rest.
        out, per_note = [], Counter()
        for c, s in scored:
            if per_note[id(c.note)] >= 2:
                continue
            per_note[id(c.note)] += 1
            out.append((c, s))
            if len(out) >= k:
                break
        return out

    def find_note(self, title: str) -> Note | None:
        self.refresh()
        t = title.strip().lower().removesuffix(".md")
        if not t or not self.notes:
            return None
        for n in self.notes:
            if n.title.lower() == t or n.rel.lower().removesuffix(".md") == t:
                return n
        starts = [n for n in self.notes if n.title.lower().startswith(t)]
        if starts:
            return min(starts, key=lambda n: len(n.title))
        best = difflib.get_close_matches(t, [n.title.lower() for n in self.notes], n=1, cutoff=0.6)
        if best:
            return next(n for n in self.notes if n.title.lower() == best[0])
        return None
