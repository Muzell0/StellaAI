"""The watch folder: drop notes and documents in, she can search them. Read-only. No real files of his."""

import os
import sys
import time
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella import knowledge as kmod  # noqa: E402
from stella.knowledge import FolderWatcher, KnowledgeBase, read_document, watch_settings  # noqa: E402
from stella.tools import ToolBox  # noqa: E402

DOCX_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Physics lab 3</w:t></w:r></w:p>
<w:p><w:r><w:t>Measured the pendulum period at</w:t></w:r><w:r><w:tab/><w:t>2.01 seconds.</w:t></w:r></w:p>
<w:p><w:r><w:t>Gravity came out to 9.79 meters per second squared.</w:t></w:r></w:p>
</w:body></w:document>"""


def make_docx(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", DOCX_XML)


def snapshot(folder: Path) -> dict:
    return {p: (p.stat().st_mtime, p.read_bytes()) for p in folder.rglob("*") if p.is_file()}


@pytest.fixture
def drop(tmp_path):
    d = tmp_path / "Drop"
    d.mkdir()
    (d / "Pizza.txt").write_text("The corner spot makes the best pepperoni pizza.\n", encoding="utf-8")
    (d / "Recipe.html").write_text(
        "<html><head><style>.x{color:red}</style><script>var ignored = 'banana';</script></head>"
        "<body><h1>Garlic knots</h1><p>Brush with butter &amp; garlic, bake 12 minutes.</p></body></html>",
        encoding="utf-8")
    make_docx(d / "Lab.docx")
    (d / "Idea.md").write_text("---\ntags: [x]\n---\n# Idea\n\nA keychain remote for Stella.\n", encoding="utf-8")
    (d / "~$Lab.docx").write_text("lock file", encoding="utf-8")      # Word's lock file: skipped
    (d / "movie.mp4").write_bytes(b"\x00" * 64)                          # not a document: skipped
    return d


# ---------- reading documents ----------

def test_reads_each_document_type(drop):
    assert "pepperoni" in read_document(drop / "Pizza.txt")
    html = read_document(drop / "Recipe.html")
    assert "# Garlic knots" in html and "butter & garlic" in html and "banana" not in html and "color" not in html
    docx = read_document(drop / "Lab.docx")
    assert docx.startswith("# Physics lab 3") and "period at 2.01 seconds" in docx
    assert "tags:" not in read_document(drop / "Idea.md")


def test_broken_or_huge_documents_are_skipped_not_fatal(tmp_path, monkeypatch):
    bad = tmp_path / "Broken.docx"
    bad.write_bytes(b"not a zip at all")
    assert read_document(bad) == ""
    big = tmp_path / "Big.txt"
    big.write_text("x" * 100, encoding="utf-8")
    monkeypatch.setattr(kmod, "MAX_DOC_BYTES", 10)
    assert read_document(big) == ""


def test_pdf_without_pypdf_is_skipped_with_a_hint(tmp_path, monkeypatch, capsys):
    import builtins
    real_import = builtins.__import__

    def no_pypdf(name, *a, **k):
        if name == "pypdf":
            raise ImportError("no pypdf")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_pypdf)
    monkeypatch.setattr(kmod, "_pdf_warned", False)
    pdf = tmp_path / "Scan.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    assert read_document(pdf) == ""
    assert "pip install pypdf" in capsys.readouterr().out


# ---------- config ----------

def test_watch_folder_is_off_by_default(tmp_path):
    from stella.config import ROOT, load_config
    cfg = load_config(ROOT / "config.yaml", local=tmp_path / "no-local.yaml")
    assert watch_settings(cfg["knowledge"]) is None
    assert watch_settings({"watch_folder": "  "}) is None
    w = watch_settings({"watch_folder": "C:/Inbox", "watch_seconds": 0.2})
    assert w == {"path": "C:/Inbox", "name": "Drop folder", "seconds": 1.0}


# ---------- searching it ----------

def test_dropped_documents_are_searchable_and_readable(drop):
    before = snapshot(drop)
    kb = KnowledgeBase([], watch={"path": str(drop), "name": "Drop folder"})
    assert kb                                   # a watch folder alone is enough to turn notes on
    assert kb.search("pendulum gravity")[0][0].note.title == "Lab"
    assert kb.search("garlic knots butter")[0][0].note.title == "Recipe"
    assert kb.search("pepperoni")[0][0].note.source == "Drop folder"
    titles = {n.title for n in kb.notes}
    assert titles == {"Pizza", "Recipe", "Lab", "Idea"}       # no lock file, no video
    assert kb.stats()["watched"] == 4 and "Drop folder" in kb.stats()["sources"]
    box = ToolBox({}, knowledge=kb)
    assert "Lab" in box.run("search_notes", {"query": "pendulum"})
    assert "9.79" in box.run("read_note", {"title": "lab"})
    assert snapshot(drop) == before             # read-only: nothing was changed


def test_vault_saves_never_go_to_the_watch_folder(tmp_path, drop):
    vault = tmp_path / "Vault"
    vault.mkdir()
    (vault / "Home.md").write_text("# Home\n", encoding="utf-8")
    kb = KnowledgeBase([{"name": "Vault", "path": str(vault)}], watch={"path": str(drop)})
    assert kb.sources == [("Vault", vault.resolve())]        # the first source is still the vault
    assert kb.watch[1] == drop.resolve()


def test_vault_only_still_reads_only_markdown(tmp_path):
    vault = tmp_path / "Vault"
    vault.mkdir()
    (vault / "Note.md").write_text("# Note\n\nsnorkel\n", encoding="utf-8")
    (vault / "stray.txt").write_text("snorkel too\n", encoding="utf-8")
    kb = KnowledgeBase([{"name": "Vault", "path": str(vault)}])
    assert [n.title for n in kb.notes] == [] and kb.refresh()
    assert [n.title for n in kb.notes] == ["Note"]           # unchanged behavior for vaults


def test_watch_folder_inside_the_vault_is_indexed_once(tmp_path):
    vault = tmp_path / "Vault"
    inbox = vault / "Inbox"
    inbox.mkdir(parents=True)
    (inbox / "Dropped.md").write_text("# Dropped\n\nquokka facts\n", encoding="utf-8")
    kb = KnowledgeBase([{"name": "Vault", "path": str(vault)}], watch={"path": str(inbox)})
    kb.refresh()
    hits = [n for n in kb.notes if n.title == "Dropped"]
    assert len(hits) == 1 and hits[0].watched


def test_unchanged_documents_are_parsed_once(drop, monkeypatch):
    kb = KnowledgeBase([], watch={"path": str(drop)})
    kb.refresh()
    calls = []
    real = kmod.read_document
    monkeypatch.setattr(kmod, "read_document", lambda p: calls.append(p.name) or real(p))
    (drop / "New.txt").write_text("brand new\n", encoding="utf-8")
    assert kb.refresh()
    assert calls == ["New.txt"]                 # the .docx etc. weren't re-read


def test_recent_docs_tool(drop):
    old = time.time() - 3 * 3600
    for p in drop.iterdir():
        os.utime(p, (old, old))
    (drop / "Fresh.txt").write_text("just dropped\n", encoding="utf-8")
    kb = KnowledgeBase([], watch={"path": str(drop), "name": "Drop folder"})
    box = ToolBox({}, knowledge=kb)
    out = box.run("recent_docs", {"count": 2})
    lines = out.splitlines()
    assert "Drop folder" in lines[0]
    assert '"Fresh"' in lines[1] and "just now" in lines[1]
    assert "3 hours ago" in lines[2] and "(and 3 more)" in out


def test_recent_docs_only_offered_with_a_watch_folder(tmp_path):
    vault = tmp_path / "Vault"
    vault.mkdir()
    box = ToolBox({}, knowledge=KnowledgeBase([{"name": "V", "path": str(vault)}]))
    assert "search_notes" in box.tools and "recent_docs" not in box.tools
    assert "recent_docs" in ToolBox({}, knowledge=KnowledgeBase([], watch={"path": str(vault)})).tools


# ---------- noticing new files ----------

def test_watcher_learns_new_files_once_they_stop_changing(drop):
    kb = KnowledgeBase([], watch={"path": str(drop), "name": "Drop folder"})
    heard = []
    w = FolderWatcher(kb, seconds=1, on_new=heard.append)
    assert w.poll() == []                         # what was already there isn't news
    assert len(kb.notes) == 4                     # ...but it's indexed

    new = drop / "sub" / "Gym plan.txt"
    new.parent.mkdir()
    new.write_text("Leg day: squats", encoding="utf-8")
    assert w.poll() == []                         # just appeared: might still be copying
    with open(new, "a", encoding="utf-8") as f:   # still being written
        f.write(", lunges, calf raises\n")
    assert w.poll() == []
    assert w.poll() == ["Gym plan.txt"]           # unchanged since last check: learned
    assert heard == [["Gym plan.txt"]]
    assert "calf raises" in kb.search("lunges calf")[0][0].text
    assert w.poll() == []                         # announced once
    assert heard == [["Gym plan.txt"]]


def test_watcher_ignores_non_documents_and_empty_files(drop):
    kb = KnowledgeBase([], watch={"path": str(drop)})
    heard = []
    w = FolderWatcher(kb, on_new=heard.append)
    w.poll()
    (drop / "clip.mp4").write_bytes(b"\x00" * 10)
    (drop / "empty.txt").write_text("", encoding="utf-8")
    (drop / "draft.docx.crdownload").write_bytes(b"partial")
    w.poll()
    w.poll()
    assert heard == []


def test_watcher_handles_a_missing_folder(tmp_path):
    kb = KnowledgeBase([], watch={"path": str(tmp_path / "not yet")})
    w = FolderWatcher(kb)
    assert w.poll() == [] and w.poll() == []
    (tmp_path / "not yet").mkdir()
    (tmp_path / "not yet" / "a.txt").write_text("hello there\n", encoding="utf-8")
    w.poll()
    assert w.poll() == ["a.txt"]


def test_watcher_thread_starts_and_stops(drop):
    kb = KnowledgeBase([], watch={"path": str(drop)})
    w = FolderWatcher(kb, seconds=1)
    w.start()
    deadline = time.time() + 3
    while w._known is None and time.time() < deadline:
        time.sleep(0.02)
    assert w._known is not None
    w.stop()
    w._thread.join(timeout=3)
    assert not w._thread.is_alive()
