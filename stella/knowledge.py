"""Knowledge sources: folders of notes Stella can search and read. READ-ONLY.

Plug and play: list any folders of markdown notes in config.local.yaml, like an Obsidian vault
or a plain folder of .md files. Anyone running Stella can point her at their own notes.

    knowledge:
      sources:
        - name: My Vault
          path: C:\\Users\\you\\Documents\\Obsidian\\My Vault

How search works: every note is split into sections, and sections are ranked with BM25 (the
classic search-engine scoring: rare words that show up a lot in a section count the most,
with a boost for words in the note's title). No AI model or extra download needed, and it
re-reads changed notes automatically. Nothing here ever writes to your files.

Meaning search (optional, stella/semantic.py): if Ollama has an embedding model (nomic-embed-text),
sections are also matched by what they mean, and both rankings are merged. Without it, or whenever
Ollama has trouble, search is keyword only, exactly as before.

Watch folder (off by default): one more folder, set with knowledge.watch_folder, where you can
drop notes and documents (.md, .txt, .docx, .html, and .pdf if pypdf is installed). Anything
dropped there becomes searchable like a note, and FolderWatcher notices new files on its own
(it checks every few seconds; no extra packages). Your files are only ever read.
"""

from __future__ import annotations

import difflib
import html.parser
import math
import os
import re
import threading
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

SKIP_DIRS = {".obsidian", ".trash", ".git", ".github", "node_modules", ".stfolder"}
_FRONTMATTER = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n?", re.S)
_WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
_TOKEN = re.compile(r"[a-z0-9]+")
NOTE_TYPES = {".md"}                      # what's read from the knowledge sources (your vaults)
DOC_TYPES = {".md", ".markdown", ".txt", ".docx", ".html", ".htm", ".pdf"}   # ...and from the watch folder
MAX_DOC_BYTES = 10_000_000                # skip anything bigger (a 300-page PDF isn't a note)
WATCH_NAME = "Drop folder"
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


def _skip_file(name: str) -> bool:
    # hidden files, Office lock files (~$Report.docx), and downloads still in progress
    return name.startswith((".", "~$")) or name.lower().endswith((".tmp", ".part", ".crdownload", ".download"))


def walk_files(root: Path, types: set[str]):
    """Every readable file of the given types under root, skipping .obsidian, .git, hidden folders..."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            if not _skip_file(fn) and os.path.splitext(fn)[1].lower() in types:
                yield Path(dirpath) / fn


@dataclass
class Note:
    source: str
    rel: str            # path inside the source, like "AI Finds/Roblox Prompting.md"
    title: str
    folder: str
    body: str
    links: list[str] = field(default_factory=list)
    mtime: float = 0.0
    watched: bool = False   # came from the watch folder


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


# ---------------------------------------------------------------------- reading documents

class _HTMLText(html.parser.HTMLParser):
    """Visible text of an HTML page, with headings kept as markdown headings (for sections)."""

    BLOCK = {"p", "div", "br", "li", "tr", "section", "article", "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "template"):
            self._skip += 1
        elif tag in self.BLOCK:
            self.out.append("\n\n" + ("#" * int(tag[1]) + " " if tag[0] == "h" and tag[1:].isdigit() else ""))

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "template") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.out.append(data)


def _read_html(raw: str) -> str:
    parser = _HTMLText()
    parser.feed(raw)
    text = "".join(parser.out)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n\s*", "\n\n", text)).strip()


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _read_docx(path: Path) -> str:
    """Plain text of a Word document (paragraphs, with Heading styles kept as # headings)."""
    from xml.etree import ElementTree as ET

    with zipfile.ZipFile(path) as z:
        info = z.getinfo("word/document.xml")
        if info.file_size > 50_000_000:        # a zip bomb, not a document
            return ""
        root = ET.fromstring(z.read(info))
    lines = []
    for para in root.iter(f"{_W}p"):
        style = para.find(f"{_W}pPr/{_W}pStyle")
        level = ""
        if style is not None:
            m = re.match(r"(?i)heading\s*(\d)", style.get(f"{_W}val", ""))
            if m:
                level = "#" * int(m.group(1)) + " "
        parts = []
        for el in para.iter():
            if el.tag == f"{_W}t" and el.text:
                parts.append(el.text)
            elif el.tag in (f"{_W}tab",):
                parts.append(" ")
            elif el.tag in (f"{_W}br", f"{_W}cr"):
                parts.append("\n")
        text = "".join(parts).strip()
        if text:
            lines.append(level + text)
    return "\n\n".join(lines)


_pdf_warned = False


def _read_pdf(path: Path) -> str:
    """PDF text, only if the optional pypdf package is installed (pip install pypdf)."""
    global _pdf_warned
    try:
        from pypdf import PdfReader
    except ImportError:
        if not _pdf_warned:
            _pdf_warned = True
            print("[notes] found a PDF in your watch folder; to let her read PDFs: pip install pypdf")
        return ""
    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "").strip() for page in reader.pages[:300]).strip()


def read_document(path: Path) -> str:
    """The text of a note or document, or "" if it can't be read. Never writes anything."""
    ext = path.suffix.lower()
    try:
        if path.stat().st_size > MAX_DOC_BYTES:
            return ""
        if ext == ".docx":
            return _read_docx(path)
        if ext == ".pdf":
            return _read_pdf(path)
        raw = path.read_text(encoding="utf-8", errors="replace")
    except Exception:   # unreadable, locked by Word, half-copied, broken zip...: skip it for now
        return ""
    if ext in (".html", ".htm"):
        return _read_html(raw)
    if ext in (".md", ".markdown"):
        return _FRONTMATTER.sub("", raw, count=1)
    return raw


def watch_settings(knowledge_cfg: dict | None) -> dict | None:
    """The watch folder from config (knowledge.watch_folder), or None when it's off."""
    kc = knowledge_cfg or {}
    path = str(kc.get("watch_folder") or "").strip()
    if not path:
        return None
    return {"path": path, "name": str(kc.get("watch_name") or WATCH_NAME),
            "seconds": max(1.0, float(kc.get("watch_seconds", 10) or 10))}


def _resolve(path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(path)))).resolve()


class KnowledgeBase:
    def __init__(self, sources: list[dict] | None, watch: dict | None = None, semantic=None) -> None:
        self.sources = []
        for s in sources or []:
            path = _resolve(s.get("path", ""))
            name = s.get("name") or path.name
            self.sources.append((name, path))
        # The watch folder: (name, path), or None. Kept apart from sources, so her vault saves
        # (which go to the first source) can never land in it.
        self.watch = None
        if watch and str(watch.get("path") or "").strip():
            self.watch = (str(watch.get("name") or WATCH_NAME), _resolve(watch["path"]))
        self._docs: dict[str, tuple[float, int, str]] = {}   # path -> (mtime, size, text): parse each file once
        self.notes: list[Note] = []
        self.chunks: list[Chunk] = []
        self._fingerprint = None
        self._df: Counter = Counter()
        self._avg_len = 1.0
        self.semantic = semantic    # a stella.semantic.SemanticIndex, or None for keyword search only

    def __bool__(self) -> bool:
        return bool(self.sources) or self.watch is not None

    # ------------------------------------------------------------------ indexing

    def _roots(self):
        """(name, folder, file types, is the watch folder) for everything she reads. The watch folder
        goes first, so if it sits inside a vault its files still count as dropped-in documents."""
        if self.watch is not None:
            yield self.watch[0], self.watch[1], DOC_TYPES, True
        for name, root in self.sources:
            yield name, root, NOTE_TYPES, False

    def _scan(self) -> list[tuple[str, Path, Path, float, int, bool]]:
        files, seen = [], set()
        for name, root, types, watched in self._roots():
            if not root.is_dir():
                continue
            for p in walk_files(root, types):
                if p in seen:          # the watch folder sits inside a vault: index each file once
                    continue
                seen.add(p)
                try:
                    st = p.stat()
                except OSError:
                    continue
                files.append((name, root, p, st.st_mtime, st.st_size, watched))
        return files

    def _text(self, p: Path, mtime: float, size: int) -> str:
        key = str(p)
        cached = self._docs.get(key)
        if cached and cached[0] == mtime and cached[1] == size:
            return cached[2]
        text = read_document(p)
        self._docs[key] = (mtime, size, text)
        return text

    def refresh(self) -> bool:
        """Re-index if any note was added, removed, or changed. Returns True if it re-indexed."""
        files = self._scan()
        fp = hash(tuple((str(p), m, n) for _, _, p, m, n, _ in files))
        if fp == self._fingerprint:
            return False
        self._fingerprint = fp
        notes = []
        for name, root, p, mtime, size, watched in files:
            body = self._text(p, mtime, size)
            if watched and not body.strip():   # an empty or unreadable document: nothing to learn yet
                continue
            rel = p.relative_to(root).as_posix()
            folder = str(Path(rel).parent.as_posix())
            notes.append(Note(source=name, rel=rel, title=p.stem, folder="" if folder == "." else folder,
                              body=body, links=[m.strip() for m in _WIKILINK.findall(body)],
                              mtime=mtime, watched=watched))
        live = {str(f[2]) for f in files}
        self._docs = {k: v for k, v in self._docs.items() if k in live}   # forget deleted files
        self.notes = notes
        self._build_chunks()
        if self.semantic is not None:   # embed new or changed sections in the background
            self.semantic.schedule(self.chunks)
        return True

    def watched_notes(self) -> list[Note]:
        """What's in the watch folder, newest first."""
        self.refresh()
        return sorted((n for n in self.notes if n.watched), key=lambda n: n.mtime, reverse=True)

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
        out = {"sources": [s[0] for s in self.sources], "notes": len(self.notes), "folders": len(folders)}
        if self.watch is not None:
            out["sources"].append(self.watch[0])
            out["watched"] = sum(1 for n in self.notes if n.watched)
        return out

    # ------------------------------------------------------------------ search

    def _bm25(self, q: list[str], chunks: list[Chunk]) -> list[tuple[int, float]]:
        """[(chunk number, BM25 score)] for every section that has any of the words, best first."""
        n_docs = len(chunks)
        k1, b = 1.5, 0.75
        scored = []
        for i, c in enumerate(chunks):
            score = 0.0
            for t in q:
                tf = c.tokens.get(t)
                if not tf:
                    continue
                idf = math.log(1 + (n_docs - self._df[t] + 0.5) / (self._df[t] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * c.length / self._avg_len))
            if score > 0:
                scored.append((i, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        """The best sections for a question: [(chunk, score)], best first. Keyword (BM25) ranking,
        merged with meaning search when it's on and ready (the score is then the fused score)."""
        self.refresh()
        chunks = self.chunks
        if not chunks:
            return []
        q = tokenize(query)
        ranked = self._bm25(q, chunks) if q else []
        meaning = self.semantic.rank(query, chunks) if self.semantic is not None else None
        if meaning:
            from .semantic import fuse
            ranked = fuse(ranked, meaning)
        # At most two sections per note, so one long note doesn't crowd out the rest.
        out, per_note = [], Counter()
        for i, s in ranked:
            c = chunks[i]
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


class FolderWatcher:
    """Notices new files in the watch folder (checks every few seconds; plain polling, so it works
    the same on Windows, network drives, and synced folders) and indexes them right away.

    A file counts as new once it has stopped changing between two checks, so a document that's still
    being copied in or saved isn't learned half-written. Files already there when Stella starts are
    indexed too, just not announced. Reading is all it does: nothing in the folder is ever changed.
    """

    def __init__(self, kb: KnowledgeBase, seconds: float = 10.0, on_new=None) -> None:
        self.kb = kb
        self.seconds = max(1.0, float(seconds))
        self.on_new = on_new                     # called with [file names] when new documents are learned
        self._known: dict[str, tuple[float, int]] | None = None   # None = haven't looked yet
        self._pending: dict[str, tuple[float, int]] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _look(self) -> dict[str, tuple[float, int]]:
        if self.kb.watch is None or not self.kb.watch[1].is_dir():
            return {}
        out = {}
        for p in walk_files(self.kb.watch[1], DOC_TYPES):
            try:
                st = p.stat()
            except OSError:
                continue
            out[str(p)] = (st.st_mtime, st.st_size)
        return out

    def poll(self) -> list[str]:
        """One check. Returns the names of documents it just learned."""
        now = self._look()
        if self._known is None:                 # first look: what's already there isn't news
            self._known = now
            self.kb.refresh()
            return []
        learned = []
        for path, sig in now.items():
            if path in self._known:
                continue
            if self._pending.get(path) == sig:  # same size and time as last check: done copying
                self._known[path] = sig
                self._pending.pop(path, None)
                learned.append(path)
            else:
                self._pending[path] = sig
        for path in list(self._known):          # deleted files can come back later as "new"
            if path not in now:
                del self._known[path]
        for path in list(self._pending):
            if path not in now:
                del self._pending[path]
        if learned:
            self.kb.refresh()
            known = {n.title for n in self.kb.notes if n.watched}
            names = [Path(p).name for p in sorted(learned) if Path(p).stem in known]
            if names and self.on_new is not None:
                try:
                    self.on_new(names)
                except Exception as e:
                    print(f"[notes] {e}")
            return names
        return []

    def start(self) -> None:
        if self._thread is not None:
            return

        def run():
            while not self._stop.is_set():
                try:
                    self.poll()
                except Exception as e:   # a folder that vanished, a network drive that dropped...
                    print(f"[notes] watch folder: {e}")
                self._stop.wait(self.seconds)

        self._thread = threading.Thread(target=run, daemon=True, name="watch-folder")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
