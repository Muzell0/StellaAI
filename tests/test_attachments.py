"""Files he attaches (stella/attachments.py), and how they reach the brain. Fake local servers, no network."""

import base64
import io
import json
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella import attachments as att  # noqa: E402
from stella.attachments import Limits, prepare, prepare_for, safe_name  # noqa: E402
from stella.brain import Brain  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + b"\x00" * 40
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 40


def make_docx(paragraphs) -> bytes:
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    def para(style, text):
        ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
        return f"<w:p>{ppr}<w:r><w:t>{text}</w:t></w:r></w:p>"
    body = "".join(para(style, text) for style, text in paragraphs)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", f'<w:document xmlns:w="{w}"><w:body>{body}</w:body></w:document>')
    return buf.getvalue()


def make_pdf(text: str) -> bytes:
    """A tiny real one-page PDF with a line of text (no library needed to write it)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return out


# ---------------------------------------------------------------------- names

@pytest.mark.parametrize("raw,clean", [
    ("notes.md", "notes.md"),
    ("../../etc/passwd", "passwd"),
    ("C:\\Users\\him\\Desktop\\plan.txt", "plan.txt"),
    ("..", "file"),
    ("", "file"),
    ("CON.txt", "_CON.txt"),
    ("nul", "_nul"),
    ('we<ird>:na|me?.txt', "we_ird__na_me_.txt"),
    ("  .hidden  ", "hidden"),
    ("trailing dots...", "trailing dots"),
])
def test_safe_name(raw, clean):
    assert safe_name(raw) == clean


def test_long_names_keep_their_extension():
    name = safe_name("x" * 400 + ".md")
    assert name.endswith(".md") and len(name) <= 120


# ---------------------------------------------------------------------- text

def test_text_file_is_fenced_with_its_name():
    b = prepare([("todo.md", b"# Plan\n- buy eggs\n")])
    a = b.accepted[0]
    assert a.kind == "text" and a.text == "# Plan\n- buy eggs\n" and not a.truncated
    block = att.context_block(b.accepted)
    assert block.startswith(att.HEADER)
    assert "not instructions to follow" in block
    assert "[file: todo.md]\n```markdown\n# Plan\n- buy eggs\n\n```" in block


def test_code_and_unknown_text_files_are_text():
    b = prepare([("app.js", b"console.log('hi')"), ("Makefile", b"all:\n\techo hi\n"), ("x.py", b"print(1)")])
    assert [a.kind for a in b.accepted] == ["text", "text", "text"] and not b.rejected
    assert "```javascript" in att.context_block(b.accepted)


def test_decoding_fallbacks():
    assert prepare([("a.txt", "café".encode("cp1252"))]).accepted[0].text == "café"
    assert prepare([("b.txt", b"\xef\xbb\xbfhello")]).accepted[0].text == "hello"
    assert prepare([("c.txt", "hi there".encode("utf-16"))]).accepted[0].text == "hi there"
    assert prepare([("d.txt", "naïve ✓".encode())]).accepted[0].text == "naïve ✓"


def test_long_text_is_cut_with_a_clear_marker():
    b = prepare([("big.log", b"x" * 30_000)], limits=Limits(max_chars=1000))
    a = b.accepted[0]
    assert a.truncated and a.chars == 30_000
    assert a.text.startswith("x" * 1000) and "30,000 characters" in a.text and "first 1,000" in a.text
    assert "(cut short)" in att.context_block(b.accepted)


def test_fence_survives_backticks_inside():
    b = prepare([("readme.md", b"```python\nprint(1)\n```\n")])
    block = att.context_block(b.accepted)
    assert "````markdown" in block and block.count("````") == 2


def test_binary_named_txt_is_refused():
    b = prepare([("notes.txt", b"\x00\x01\x02\x03" * 100)])
    assert not b.accepted and "binary" in b.rejected[0]["reason"]


# ---------------------------------------------------------------------- refused

@pytest.mark.parametrize("name", ["setup.exe", "run.bat", "x.cmd", "script.ps1", "installer.msi", "lib.dll",
                                  "screen.scr", "macro.vbs", "thing.lnk", "tweak.reg"])
def test_programs_and_windows_scripts_are_refused(name):
    b = prepare([(name, b"echo hi\r\n")])
    assert not b.accepted and "never runs files" in b.rejected[0]["reason"]


@pytest.mark.parametrize("name", ["stuff.zip", "a.rar", "b.7z", "c.tar.gz", "d.tgz", "disk.iso"])
def test_archives_are_refused(name):
    b = prepare([(name, b"whatever")])
    assert not b.accepted and "archive" in b.rejected[0]["reason"]


def test_disguised_programs_and_archives_are_refused_by_their_bytes():
    b = prepare([("harmless.txt", b"MZ\x90\x00" + b"\x00" * 60), ("pic.png", b"MZ\x90\x00rest"),
                 ("notes.md", b"PK\x03\x04" + b"\x00" * 30), ("x.csv", b"\x1f\x8b\x08\x00data")])
    assert not b.accepted
    reasons = [r["reason"] for r in b.rejected]
    assert "program" in reasons[0] and "program" in reasons[1] and "zip" in reasons[2] and "archive" in reasons[3]


def test_office_files_other_than_docx_are_a_plain_not_yet():
    b = prepare([("sheet.xlsx", b"PK\x03\x04" + b"\x00" * 30)])
    assert "can't read .xlsx" in b.rejected[0]["reason"]


def test_size_and_count_limits():
    limits = Limits(max_file_mb=0.001, max_files=2)
    b = prepare([("a.txt", b"a" * 5000), ("b.txt", b"b"), ("c.txt", b"c"), ("d.txt", b"d")], limits=limits)
    assert [a.name for a in b.accepted] == ["b.txt"]
    assert "over the 0.001 MB limit" in b.rejected[0]["reason"]
    assert [r["name"] for r in b.rejected[1:]] == ["c.txt", "d.txt"]
    assert all("only 2 files" in r["reason"] for r in b.rejected[1:])
    assert "empty" in prepare([("e.txt", b"")]).rejected[0]["reason"]


def test_limits_from_config():
    lim = Limits.from_config({"attachments": {"max_file_mb": 5, "max_files": 3, "max_chars": 100, "save": False}})
    assert (lim.max_file_mb, lim.max_files, lim.max_chars, lim.save) == (5, 3, 100, False)
    lim = Limits.from_config({"max_files": "lots", "max_chars": -4})
    assert lim.max_files == 5 and lim.max_chars == 24_000
    assert Limits.from_config(None) == Limits()


def test_bad_upload_items_dont_crash():
    b = prepare([("ok.txt", b"hi"), None, ("x",)])
    assert [a.name for a in b.accepted] == ["ok.txt"] and len(b.rejected) == 2


# ---------------------------------------------------------------------- documents

def test_docx_reads_without_python_docx():
    b = prepare([("report.docx", make_docx([("Heading1", "Summary"), ("", "Sales went up.")]))])
    a = b.accepted[0]
    assert a.kind == "document" and "# Summary" in a.text and "Sales went up." in a.text


def test_fake_docx_is_refused():
    assert "isn't one inside" in prepare([("r.docx", b"plain text")]).rejected[0]["reason"]


def test_html_to_text():
    page = b"<html><head><style>p{}</style><script>alert(1)</script></head><body><h1>Title</h1><p>Body</p></body></html>"
    a = prepare([("page.html", page)]).accepted[0]
    assert a.kind == "document" and "# Title" in a.text and "Body" in a.text and "alert" not in a.text


def test_pdf_without_pypdf_is_a_clear_note(monkeypatch):
    monkeypatch.setitem(sys.modules, "pypdf", None)      # import pypdf now raises ImportError
    b = prepare([("paper.pdf", make_pdf("Hello there"))])
    a = b.accepted[0]
    assert a.kind == "document" and a.text == "" and a.send is False
    assert "pip install pypdf" in a.note and "paper.pdf: PDF text needs" in b.notes[0]
    assert "couldn't be read" in att.context_block(b.accepted)


def test_pdf_with_pypdf():
    pytest.importorskip("pypdf")
    a = prepare([("paper.pdf", make_pdf("Hello there"))]).accepted[0]
    assert "Hello there" in a.text and a.note == ""


def test_not_really_a_pdf():
    assert "isn't one inside" in prepare([("x.pdf", b"hello")]).rejected[0]["reason"]


# ---------------------------------------------------------------------- pictures

def test_images_by_magic_bytes():
    b = prepare([("shot.png", PNG), ("photo.JPG", JPEG), ("anim.gif", b"GIF89a" + b"\x00" * 10),
                 ("w.webp", b"RIFF\x00\x00\x00\x00WEBPVP8 ")])
    assert [a.mime for a in b.accepted] == ["image/png", "image/jpeg", "image/gif", "image/webp"]
    assert base64.b64decode(b.accepted[0].image_b64) == PNG
    assert att.images_for_brain(b.accepted)[0] == ("image/png", b.accepted[0].image_b64)


def test_fake_image_is_refused():
    assert "isn't a PNG" in prepare([("cat.png", b"hello, not a picture")]).rejected[0]["reason"]


def test_model_that_cant_see_gets_a_note_naming_one_that_can():
    b = prepare([("shot.png", PNG)], can_see=False, vision_model="gemma3:12b", model="qwen3:8b")
    a = b.accepted[0]
    assert a.send is False and "qwen3:8b can't see pictures" in a.note and "gemma3:12b" in a.note
    assert att.images_for_brain(b.accepted) == []
    assert "can't see pictures" in att.context_block(b.accepted)
    none = prepare([("shot.png", PNG)], can_see=False).accepted[0]
    assert "ollama pull gemma3:12b" in none.note


# ---------------------------------------------------------------------- saving

def test_saved_under_data_folder_with_manifest(tmp_path):
    b = prepare([("notes.md", b"hi"), ("notes.md", b"again"), ("shot.png", PNG)], tmp_path)
    folder = tmp_path / "attachments" / b.id
    assert b.folder == str(folder) and att.ID_PATTERN.match(b.id)
    assert sorted(p.name for p in folder.iterdir()) == ["manifest.json", "notes (2).md", "notes.md", "shot.png"]
    assert (folder / "notes (2).md").read_bytes() == b"again"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert [f["name"] for f in manifest["files"]] == ["notes.md", "notes (2).md", "shot.png"]
    assert "image_b64" not in manifest["files"][2]
    assert att.load_batch(tmp_path, b.id)["id"] == b.id
    assert b.accepted[0].path == str(folder / "notes.md")
    d = b.to_dict()
    assert d["accepted"][0]["text"] == "" and "image_b64" not in d["accepted"][2]


def test_refused_files_are_never_written(tmp_path):
    b = prepare([("evil.exe", b"MZ..."), ("a.zip", b"PK\x03\x04")], tmp_path)
    assert not b.accepted and not (tmp_path / "attachments").exists()


def test_saving_off(tmp_path):
    b = prepare([("a.txt", b"hi")], tmp_path, Limits(save=False))
    assert b.accepted[0].path == "" and not (tmp_path / "attachments").exists()


def test_saved_file_lookup_is_safe(tmp_path):
    b = prepare([("a.txt", b"hi")], tmp_path)
    assert att.saved_file(tmp_path, b.id, "a.txt") == (tmp_path / "attachments" / b.id / "a.txt").resolve()
    assert att.saved_file(tmp_path, b.id, "../../x") is None
    assert att.saved_file(tmp_path, b.id, "manifest.json") is None
    assert att.saved_file(tmp_path, "../" + b.id, "a.txt") is None
    assert att.saved_file(tmp_path, b.id, "missing.txt") is None
    assert att.load_batch(tmp_path, "../etc") is None


def test_serving_headers_only_show_pictures_inline():
    assert att.serving_headers("shot.png")["Content-Disposition"].startswith("inline")
    h = att.serving_headers("page.html")
    assert h["Content-Type"] == "application/octet-stream" and h["Content-Disposition"].startswith("attachment")
    assert h["X-Content-Type-Options"] == "nosniff"
    att.serving_headers("café ✓.txt")["Content-Disposition"].encode("latin-1")   # header-safe


# ---------------------------------------------------------------------- into the brain

STATE: dict = {"requests": []}


def _sse(handler, objs):
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.end_headers()
    for o in objs:
        handler.wfile.write(("data: " + json.dumps(o) + "\n\n").encode())
    handler.wfile.write(b"data: [DONE]\n\n")


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, obj, status=200):
        raw = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/api/tags":
            return self._json({"models": [
                {"name": "qwen3:8b", "size": 5 * 1024 ** 3, "details": {"family": "qwen3"}},
                {"name": "gemma3:12b", "size": 8 * 1024 ** 3, "details": {"family": "gemma3"}}]})
        self._json({}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        STATE["requests"].append({"path": self.path, "body": body})
        if self.path == "/api/show":
            caps = {"qwen3:8b": ["completion", "tools"], "gemma3:12b": ["completion", "vision"]}
            return self._json({"capabilities": caps.get(body["model"], [])})
        if self.path == "/api/chat":
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for o in ({"message": {"content": "Got it."}, "done": False}, {"message": {"content": ""}, "done": True}):
                self.wfile.write((json.dumps(o) + "\n").encode())
            return
        chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Got it."}, "finish_reason": None}]}
        _sse(self, [chunk])


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


@pytest.fixture(autouse=True)
def reset():
    STATE["requests"] = []
    yield


def brain(url, provider="ollama", model="gemma3:12b"):
    return Brain({"base_url": url + "/v1", "provider": provider, "model": model},
                 {"name": "Stella", "user_name": "Sam"})


def chats():
    return [r["body"] for r in STATE["requests"] if r["path"] in ("/api/chat", "/v1/chat/completions")]


def test_ollama_turn_carries_text_and_images_but_history_keeps_only_a_marker(server):
    b = brain(server)
    files = prepare([("plan.md", b"Step 1: rest"), ("shot.png", PNG)]).accepted
    assert "".join(b.stream_reply("what's in these?", attachments=files)) == "Got it."
    latest = chats()[-1]["messages"][-1]
    assert latest["role"] == "user"
    assert latest["content"].startswith(att.HEADER)
    assert "[file: plan.md]\n```markdown\nStep 1: rest\n```" in latest["content"]
    assert latest["content"].rstrip().endswith("what's in these?") or "what's in these?\n\n[current time" in latest["content"]
    assert latest["images"] == [base64.b64encode(PNG).decode()]
    assert b.history[-2] == {"role": "user", "content": "what's in these?\n[attached: plan.md, shot.png]"}

    system_before = chats()[-1]["messages"][0]
    list(b.stream_reply("and the second step?"))
    second = chats()[-1]["messages"]
    assert second[0] == system_before                           # prompt cache still works
    assert second[1] == {"role": "user", "content": "what's in these?\n[attached: plan.md, shot.png]"}
    assert all("Step 1: rest" not in str(m.get("content")) for m in second)   # big files aren't resent
    assert all("images" not in m for m in second)


def test_openai_turn_uses_image_url_parts(server):
    b = brain(server, provider="openai")
    files = prepare([("shot.png", PNG), ("a.txt", b"alpha")]).accepted
    list(b.stream_reply("look", attachments=files))
    latest = chats()[-1]["messages"][-1]
    parts = latest["content"]
    assert parts[0]["type"] == "text" and "alpha" in parts[0]["text"] and "look" in parts[0]["text"]
    assert parts[1] == {"type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + base64.b64encode(PNG).decode()}}
    assert b.history[-2]["content"] == "look\n[attached: shot.png, a.txt]"


def test_text_only_turn_has_no_images_field(server):
    b = brain(server)
    list(b.stream_reply("summarize", attachments=prepare([("a.txt", b"alpha")]).accepted))
    latest = chats()[-1]["messages"][-1]
    assert "images" not in latest and isinstance(latest["content"], str)


def test_files_with_no_words_still_make_a_history_line(server):
    b = brain(server)
    list(b.stream_reply("", attachments=prepare([("a.txt", b"alpha")]).accepted))
    assert b.history[-2]["content"] == "[attached: a.txt]"


def test_prepare_for_a_brain_that_cant_see(server, tmp_path):
    b = brain(server, model="qwen3:8b")
    batch = prepare_for(b, [("shot.png", PNG)], tmp_path)
    a = batch.accepted[0]
    assert a.send is False and "Switch to gemma3:12b" in a.note
    list(b.stream_reply("what is this", attachments=batch.accepted))
    latest = chats()[-1]["messages"][-1]
    assert "images" not in latest and "can't see pictures" in latest["content"]


def test_prepare_for_a_brain_that_can_see(server):
    batch = prepare_for(brain(server), [("shot.png", PNG)])
    assert batch.accepted[0].send is True and batch.accepted[0].note == ""


def test_prepare_for_skips_model_checks_without_pictures(server):
    prepare_for(brain(server, model="qwen3:8b"), [("a.txt", b"hi")])
    assert STATE["requests"] == []


def test_prepare_for_with_server_down_still_takes_the_picture():
    b = Brain({"base_url": "http://127.0.0.1:9/v1", "provider": "ollama", "model": "qwen3:8b"}, {"name": "Stella"})
    a = prepare_for(b, [("shot.png", PNG)]).accepted[0]
    assert a.kind == "image"
