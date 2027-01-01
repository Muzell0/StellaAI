"""Her page's model picker, file attachments and installable phone app, wired end to end: the routes do
what they say and sit behind the same checks as every other route (this PC with no key, a paired phone
with its cookie, nobody else; POSTs need X-Stella and a matching Origin), and the main loop carries the
files into the brain, the chat file and the cut-off paths. Fake Ollama, fake brain, real HTTP on 127.0.0.1."""

import base64
import http.client
import json
import queue
import struct
import sys
import threading
import time
import uuid
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from stella import attachments, core, models, modes  # noqa: E402
from stella.chats import ChatSession, ChatStore  # noqa: E402
from stella.web import Bus, WebServer, WebText, parse_multipart  # noqa: E402
from test_phone import PHONE, PHONE_HOST, TOKEN, free_port, phone, request  # noqa: E402

GB = 1024 ** 3


def png(w=2, h=2) -> bytes:
    """A real (tiny) PNG."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    raw = b"".join(b"\x00" + b"\xff\x80\x00" * w for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


# ---------------------------------------------------------------- a fake Ollama

OLLAMA = {"up": True, "requests": [], "chats": []}
TAGS = [
    {"name": "qwen3:8b", "size": int(5.2 * GB), "details": {"family": "qwen3", "parameter_size": "8.2B"}},
    {"name": "gemma3:12b", "size": int(8.1 * GB), "details": {"family": "gemma3", "parameter_size": "12.2B"}},
    {"name": "qwen3:32b", "size": int(20 * GB), "details": {"family": "qwen3", "parameter_size": "32B"}},
    {"name": "nomic-embed-text:latest", "size": 274 * 1024 * 1024, "details": {"family": "nomic-bert"}},
]
SHOW = {"qwen3:8b": ["completion", "tools", "thinking"], "gemma3:12b": ["completion", "vision"],
        "qwen3:32b": ["completion", "tools", "thinking"], "nomic-embed-text:latest": ["embedding"]}


class FakeOllama(BaseHTTPRequestHandler):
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
        OLLAMA["requests"].append(self.path)
        if self.path == "/api/tags":
            return self._json({"models": TAGS})
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        OLLAMA["requests"].append(self.path)
        if self.path == "/api/show" and body.get("model") in SHOW:
            return self._json({"capabilities": SHOW[body["model"]]})
        if self.path == "/api/chat":
            OLLAMA["chats"].append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for obj in ({"message": {"content": "A tiny orange square."}, "done": False},
                        {"message": {"content": ""}, "done": True}):
                self.wfile.write((json.dumps(obj) + "\n").encode())
            return
        self._json({"error": "model not found"}, 404)


@pytest.fixture(scope="module")
def ollama():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


class PageBrain:
    """What the web thread reads off her brain: the model, its warm-up and where her server is."""
    history, history_turns = [], 12

    def __init__(self, base):
        self.model, self.warm_state, self.base = "qwen3:8b", "", base

    def llm_settings(self):
        return {"base_url": self.base + "/v1", "provider": "ollama", "api_key": "local"}


@pytest.fixture
def app(tmp_path, ollama, monkeypatch):
    monkeypatch.setattr(models, "vram_info", lambda *a, **k: {"total_mb": 12288, "used_mb": 1000,
                                                               "free_mb": 11800, "ollama_mb": 0})
    store = ChatStore(tmp_path / "chats")
    brain = PageBrain(ollama)
    session = ChatSession(store, brain)
    session.record("How far is the moon?", "About 384,000 km.", via="voice")
    bus, inbox = Bus(), queue.Queue()
    web = WebServer({"port": free_port(), "phone_access": True, "phone_token": TOKEN}, bus, inbox,
                    hello=lambda: {"name": "Stella"}, timers=lambda: [], log=lambda line: None, chats=session)
    web.brain, web.data_dir, web.llm_cfg = brain, tmp_path / "data", {"vram_reserve_mb": 2500}
    web.limits = attachments.Limits(max_file_mb=1, max_files=3)
    web.client_ip = lambda h: h.headers.get("X-Test-IP") or h.client_address[0]
    web.start()
    yield web, inbox, brain
    web.stop()


def multipart(files, fields=None):
    boundary = "----stella" + uuid.uuid4().hex
    out = b""
    for k, v in (fields or {}).items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").encode()
    for name, data in files:
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{name}\"\r\n"
                "Content-Type: application/octet-stream\r\n\r\n").encode("utf-8") + data + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return f"multipart/form-data; boundary={boundary}", out


def upload(web, files, fields=None, ip=None, host=None, headers=None):
    ctype, body = multipart(files, fields)
    conn = http.client.HTTPConnection("127.0.0.1", web.port, timeout=5)
    h = {"Host": host or f"127.0.0.1:{web.port}", "Content-Type": ctype, "X-Stella": "1", **(headers or {})}
    if ip:
        h["X-Test-IP"] = ip
    conn.request("POST", "/api/attach", body=body, headers=h)
    r = conn.getresponse()
    out = r.status, r.read()
    conn.close()
    return out[0], (json.loads(out[1]) if out[1].startswith(b"{") else out[1])


def phone_upload(web, files, cookie=True, ip=PHONE):
    from stella.web import COOKIE, cookie_value
    host = f"{PHONE_HOST}:{web.port}"
    h = {"Origin": f"http://{host}"}
    if cookie:
        h["Cookie"] = f"{COOKIE}={cookie_value(TOKEN)}"
    return upload(web, files, ip=ip, host=host, headers=h)


def local(web, method, path, body=None):
    return request(web, method, path, headers={"X-Stella": "1"} if method == "POST" else {}, body=body)


# ---------------------------------------------------------------- the model picker

def test_models_lists_chat_models_with_fit_and_suggestions(app):
    web, _, _ = app
    status, _, body = local(web, "GET", "/api/models")
    data = json.loads(body)
    assert status == 200 and data["ok"] and data["current"] == "qwen3:8b" and data["provider"] == "ollama"
    names = [m["name"] for m in data["models"]]
    assert "nomic-embed-text:latest" not in names and set(names) == {"qwen3:8b", "gemma3:12b", "qwen3:32b"}
    fit = {m["name"]: m["fit"] for m in data["models"]}
    assert fit["qwen3:8b"] == "fits" and fit["qwen3:32b"] == "too_big"
    caps = {m["name"]: m["capabilities"] for m in data["models"]}
    assert caps["gemma3:12b"]["vision"] and caps["qwen3:8b"]["tools"] and not caps["qwen3:8b"]["vision"]
    sugg = {s["name"]: s for s in data["suggestions"]}
    assert sugg["qwen3:14b"]["command"] == "ollama pull qwen3:14b" and not sugg["qwen3:14b"]["installed"]
    assert sugg["qwen3:8b"]["installed"]
    assert data["warm"] == "ready" and data["busy"] is False


def test_models_says_plainly_when_ollama_isnt_answering(app):
    web, _, brain = app
    brain.base = f"http://127.0.0.1:{free_port()}"          # nothing listens there
    data = json.loads(local(web, "GET", "/api/models")[2])
    assert data["ok"] is False and data["models"] == [] and "reach Ollama" in data["reason"]


def test_busy_and_warming_are_reported(app):
    web, _, brain = app
    brain.warm_state = "warming"
    web.bus.emit("state", state="thinking")
    data = json.loads(local(web, "GET", "/api/models")[2])
    assert data["warm"] == "warming" and data["busy"] is True


def test_switching_is_queued_for_the_main_loop(app):
    web, inbox, brain = app
    assert local(web, "POST", "/api/model", {"name": "gemma3:12b"})[0] == 200
    assert inbox.get_nowait() == ("model", "gemma3:12b")
    assert brain.model == "qwen3:8b"                                 # nothing changed on the web thread
    for bad in ("", "rm -rf /", "a" * 300, 7, None, "../x"):
        assert local(web, "POST", "/api/model", {"name": bad})[0] == 400
    assert inbox.empty()


def test_picker_off_without_a_brain(tmp_path):
    inbox = queue.Queue()
    web = WebServer({"port": free_port()}, Bus(), inbox, hello=lambda: {}, timers=lambda: [])
    web.start()
    try:
        assert request(web, "GET", "/api/models")[0] == 404
        assert request(web, "POST", "/api/model", headers={"X-Stella": "1"}, body={"name": "qwen3:8b"})[0] == 404
        assert upload(web, [("a.txt", b"hi")])[0] == 404
        assert inbox.empty()
    finally:
        web.stop()


# ---------------------------------------------------------------- attachments

def test_upload_reads_saves_and_explains(app):
    web, _, _ = app
    status, batch = upload(web, [("notes.md", b"# Plan\nbuy milk"), ("shot.png", png()),
                                 ("setup.exe", b"MZ\x90\x00rest")])
    assert status == 200
    accepted = {a["name"]: a for a in batch["accepted"]}
    assert set(accepted) == {"notes.md", "shot.png"}
    assert accepted["shot.png"]["kind"] == "image" and accepted["shot.png"]["send"] is False
    assert "gemma3:12b" in accepted["shot.png"]["note"]          # her model can't see; names one that can
    assert batch["rejected"][0]["name"] == "setup.exe" and "program" in batch["rejected"][0]["reason"]
    assert "folder" not in batch and all("path" not in a for a in batch["accepted"])   # no paths leave the PC
    folder = web.data_dir / "attachments" / batch["id"]
    assert (folder / "notes.md").read_bytes().startswith(b"# Plan") and not (folder / "setup.exe").exists()


def test_send_carries_the_files_once(app):
    web, inbox, _ = app
    _, batch = upload(web, [("notes.md", b"milk, eggs")])
    assert local(web, "POST", "/api/send", {"text": "what's on this?", "attachments": batch["id"]})[0] == 200
    kind, msg = inbox.get_nowait()
    assert kind == "web" and msg == "what's on this?" and msg.batch == batch["id"]
    assert [a.name for a in msg.attachments] == ["notes.md"] and "milk" in msg.attachments[0].text
    status, _, body = local(web, "POST", "/api/send", {"text": "again", "attachments": batch["id"]})
    assert status == 409 and "Attach them again" in json.loads(body)["error"] and inbox.empty()


def test_files_with_no_words_still_go(app):
    web, inbox, _ = app
    _, batch = upload(web, [("list.txt", b"milk")])
    assert json.loads(local(web, "POST", "/api/send", {"text": "  ", "attachments": batch["id"]})[2])["ok"]
    msg = inbox.get_nowait()[1]
    assert msg == "" and bool(msg) and msg.attachments
    assert json.loads(local(web, "POST", "/api/send", {"text": ""})[2])["ok"] is False and inbox.empty()
    assert not WebText("") and WebText("hi") and WebText("hi").attachments == []


def test_adding_more_and_removing_before_sending(app):
    web, inbox, _ = app
    root = web.data_dir / "attachments"
    _, first = upload(web, [("a.txt", b"one")])
    _, both = upload(web, [("a.txt", b"two"), ("b.txt", b"three"), ("c.exe", b"MZ")], fields={"to": first["id"]})
    assert both["id"] == first["id"] and [a["name"] for a in both["accepted"]] == ["a.txt", "a (2).txt", "b.txt"]
    assert [r["name"] for r in both["rejected"]] == ["c.exe"]                  # only this upload's refusals
    folder = root / first["id"]
    assert (folder / "a (2).txt").read_bytes() == b"two" and len(list(root.iterdir())) == 1
    manifest = json.loads((folder / "manifest.json").read_text())
    assert [f["name"] for f in manifest["files"]] == ["a.txt", "a (2).txt", "b.txt"]
    _, full = upload(web, [("d.txt", b"four")], fields={"to": first["id"]})       # the limit is 3 a message
    assert len(full["accepted"]) == 3 and "only 3 files" in full["rejected"][0]["reason"]
    assert len(list(root.iterdir())) == 1
    status, _, body = local(web, "POST", "/api/attach/remove", {"id": first["id"], "name": "a.txt"})
    left = json.loads(body)
    assert status == 200 and [a["name"] for a in left["accepted"]] == ["a (2).txt", "b.txt"]
    assert not (folder / "a.txt").exists() and (folder / "b.txt").exists()
    for name in ("a (2).txt", "b.txt"):
        left = json.loads(local(web, "POST", "/api/attach/remove", {"id": first["id"], "name": name})[2])
    assert left["id"] is None and left["accepted"] == [] and not folder.exists()     # last one off: all gone
    assert local(web, "POST", "/api/attach/remove", {"id": first["id"], "name": "b.txt"})[0] == 404
    _, gone = upload(web, [("e.txt", b"five")], fields={"to": first["id"]})          # expired id: a new batch
    assert gone["id"] and gone["id"] != first["id"]


def test_discard_deletes_unsent_files_only(app):
    web, inbox, _ = app
    root = web.data_dir / "attachments"
    _, waiting = upload(web, [("a.txt", b"one")])
    assert local(web, "POST", "/api/attach/discard", {"id": waiting["id"]})[0] == 200
    assert not (root / waiting["id"]).exists()
    _, sent = upload(web, [("c.txt", b"three")])
    local(web, "POST", "/api/send", {"text": "read it", "attachments": sent["id"]})
    inbox.get_nowait()
    for bad in (sent["id"], "../chats", "", None, 5):            # a sent batch belongs to its chat now
        assert local(web, "POST", "/api/attach/discard", {"id": bad})[0] == 200
        assert local(web, "POST", "/api/attach/remove", {"id": bad, "name": "c.txt"})[0] == 404
    assert (root / sent["id"] / "c.txt").exists()


def test_hard_limits_are_enforced_before_reading(app):
    web, _, _ = app
    conn = http.client.HTTPConnection("127.0.0.1", web.port, timeout=5)
    conn.putrequest("POST", "/api/attach")
    for k, v in {"Host": f"127.0.0.1:{web.port}", "X-Stella": "1", "Content-Type": "multipart/form-data; boundary=x",
                 "Content-Length": str(50 * 1024 * 1024)}.items():
        conn.putheader(k, v)
    conn.endheaders()
    r = conn.getresponse()
    assert r.status == 413 and b"at most 3 files of 1 MB" in r.read()
    conn.close()
    status, batch = upload(web, [("big.txt", b"x" * (1024 * 1024 + 10))])       # one file over, the rest fine
    assert status == 200 and "over the 1 MB limit" in batch["rejected"][0]["reason"]
    status, batch = upload(web, [(f"{i}.txt", b"hi") for i in range(5)])
    assert len(batch["accepted"]) == 3 and "only 3 files" in batch["rejected"][0]["reason"]
    assert request(web, "POST", "/api/attach", headers={"X-Stella": "1"}, body={"x": 1})[0] == 415


def test_saved_files_come_back_safely(app):
    web, _, _ = app
    _, batch = upload(web, [("shot.png", png()), ("page.html", b"<script>alert(1)</script>"),
                            ("caf\u00e9 notes.txt", b"hi")])
    bid = batch["id"]
    status, headers, body = local(web, "GET", f"/api/attachments/{bid}/shot.png")
    assert status == 200 and headers["content-type"] == "image/png" and body == png()
    assert headers["x-content-type-options"] == "nosniff" and headers["content-disposition"].startswith("inline")
    status, headers, body = local(web, "GET", f"/api/attachments/{bid}/page.html")
    assert status == 200 and headers["content-type"] == "application/octet-stream"
    assert headers["content-disposition"].startswith("attachment") and "sandbox" in headers["content-security-policy"]
    assert local(web, "GET", f"/api/attachments/{bid}/caf%C3%A9%20notes.txt")[0] == 200
    for bad in (f"{bid}/manifest.json", f"{bid}/..%2F..%2Fchats%2Fstate.json", f"{bid}/%2e%2e",
                "..%2F..%2Fmain.py/x", f"{bid}/missing.txt", "20990101-000000-abcdef/shot.png",
                f"{bid}/shot.png/extra", f"{bid}"):
        assert local(web, "GET", f"/api/attachments/{bad}")[0] == 404, bad


def test_parse_multipart_keeps_names_and_fields():
    ctype, body = multipart([("r\u00e9sum\u00e9.txt", b"a\r\nb"), ("x.bin", b"\x00--\r\n\x01")], {"replace": "id1"})
    files, fields = parse_multipart(ctype, body)
    assert files == [("r\u00e9sum\u00e9.txt", b"a\r\nb"), ("x.bin", b"\x00--\r\n\x01")] and fields == {"replace": "id1"}
    assert parse_multipart("multipart/form-data", body) == ([], {})
    assert parse_multipart(ctype, b"garbage") == ([], {})


# ---------------------------------------------------------------- the installable phone app

def test_manifest_icons_and_service_worker(app):
    web, _, _ = app
    status, headers, body = local(web, "GET", "/manifest.webmanifest")
    man = json.loads(body)
    assert status == 200 and headers["content-type"].startswith("application/manifest+json")
    assert man["name"] == "Stella" and man["short_name"] == "Stella" and man["display"] == "standalone"
    assert man["start_url"] == "/" and man["theme_color"] and man["background_color"]
    sizes = {i["sizes"]: i["src"] for i in man["icons"]}
    for size, src in sizes.items():
        status, headers, png_bytes = local(web, "GET", src)
        w, h = struct.unpack(">II", png_bytes[16:24])
        assert status == 200 and headers["content-type"] == "image/png" and f"{w}x{h}" == size
    assert {"192x192", "512x512"} <= set(sizes)
    status, _, icon = local(web, "GET", "/icons/apple-touch-icon.png")
    assert status == 200 and struct.unpack(">II", icon[16:24]) == (180, 180)
    status, headers, sw = local(web, "GET", "/sw.js")
    sw = sw.decode()
    assert status == 200 and headers["content-type"].startswith("text/javascript")
    assert '"/api/"' in sw and '"/events"' in sw and "SHELL" in sw


def test_page_is_ready_for_the_home_screen(app):
    web, _, _ = app
    html = local(web, "GET", "/")[2].decode()
    assert '<link rel="manifest" href="/manifest.webmanifest" crossorigin="use-credentials">' in html
    assert 'rel="apple-touch-icon"' in html and 'name="apple-mobile-web-app-capable" content="yes"' in html
    assert "apple-mobile-web-app-status-bar-style" in html and "viewport-fit=cover" in html
    assert "env(safe-area-inset-bottom" in html and "var(--sab)" in html and 'register("/sw.js")' in html


def test_unpaired_page_offers_to_pair_right_there(app):
    web, _, _ = app
    status, _, body = phone(web, "GET", "/", cookie=False)
    assert status == 401 and b'name=key type=password' in body and b"home screen" in body


# ---------------------------------------------------------------- the access check on every new route

NEW_GETS = ["/api/models", "/manifest.webmanifest", "/sw.js", "/icons/stella-192.png",
            "/icons/stella-512.png", "/icons/apple-touch-icon.png"]
NEW_POSTS = [("/api/model", {"name": "gemma3:12b"}), ("/api/attach/discard", {"id": "x"}),
             ("/api/attach/remove", {"id": "x", "name": "a.txt"})]


def saved(web):
    _, batch = upload(web, [("shot.png", png())])
    return f"/api/attachments/{batch['id']}/shot.png"


def test_unpaired_phone_is_refused_everywhere_new(app):
    web, inbox, _ = app
    for path in NEW_GETS + [saved(web)]:
        status, _, body = phone(web, "GET", path, cookie=False)
        assert status == 401 and b"qwen3" not in body and b"PNG" not in body and b"Stella\"" not in body, path
    for path, body in NEW_POSTS:
        assert phone(web, "POST", path, cookie=False, body=body)[0] == 401
    status, _ = phone_upload(web, [("a.txt", b"hi")], cookie=False)
    assert status == 401
    assert phone(web, "POST", "/api/send", cookie=False, body={"text": "hi", "attachments": "x"})[0] == 401
    assert inbox.empty() and len(list((web.data_dir / "attachments").iterdir())) == 1   # only saved()'s own


@pytest.mark.parametrize("ip", ["192.168.1.50", "8.8.8.8"])
def test_strangers_are_refused_everywhere_new(app, ip):
    web, inbox, _ = app
    for path in NEW_GETS + [saved(web)]:
        assert phone(web, "GET", path, ip=ip)[0] == 403
    for path, body in NEW_POSTS:
        assert phone(web, "POST", path, ip=ip, body=body)[0] == 403
    assert phone_upload(web, [("a.txt", b"hi")], ip=ip)[0] == 403
    assert inbox.empty()


def test_paired_phone_gets_everything_new(app):
    web, inbox, _ = app
    for path in NEW_GETS + [saved(web)]:
        assert phone(web, "GET", path)[0] == 200, path
    assert phone(web, "POST", "/api/model", body={"name": "gemma3:12b"})[0] == 200
    assert inbox.get_nowait() == ("model", "gemma3:12b")
    status, batch = phone_upload(web, [("a.txt", b"hi")])
    assert status == 200 and batch["accepted"]
    assert phone(web, "POST", "/api/send", body={"text": "hi", "attachments": batch["id"]})[0] == 200
    msg = inbox.get_nowait()[1]
    assert msg.via == "phone" and msg.attachments


def test_new_posts_still_need_the_header_and_origin(app):
    web, inbox, _ = app
    for path, body in NEW_POSTS:
        assert phone(web, "POST", path, headers={"X-Stella": "0"}, body=body)[0] == 403
        assert phone(web, "POST", path, headers={"Origin": "https://evil.example"}, body=body)[0] == 403
        assert request(web, "POST", path, body=body)[0] == 403
    assert upload(web, [("a.txt", b"hi")], headers={"X-Stella": "0"})[0] == 403
    assert upload(web, [("a.txt", b"hi")], headers={"Origin": "https://evil.example"})[0] == 403
    assert inbox.empty()
    assert not (web.data_dir / "attachments").exists()


# ---------------------------------------------------------------- the main loop: files reach her brain

class FileBrain:
    """Records what each turn got. Replays an earlier reply first when `replay` is set (the copy guard)."""

    def __init__(self):
        self.history, self.last_tool_calls, self.calls = [], [], []
        self.model, self.warm_state, self.replay = "qwen3:8b", "", ""
        self.history_turns = 12

    def stream_reply(self, text, nudge="", attachments=None):
        self.calls.append({"text": text, "nudge": nudge, "files": [a.name for a in attachments or []]})
        words = (self.replay if self.replay and not nudge else "Got it, that's your shopping list. ").split(" ")
        for w in words:
            yield w + " "
        marker = attachments and attachments[0].marker
        self.remember(f"{text}\n{marker}" if marker and text else (marker or text), "".join(words))

    def remember(self, user, reply):
        if reply:
            self.history += [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]

    def set_model(self, name, warm=True):
        prev, self.model = self.model, name
        self.warm_state = "warming"
        return {"ok": True, "model": name, "previous": prev, "reason": "", "warming": True}


class Spk:
    on_first_audio, bundle_chars, fast_start = None, 0, False

    def __init__(self):
        self.said = []

    def say(self, t):
        self.said.append(t)

    def wait(self):
        pass

    def chime(self, k):
        pass

    def begin(self):
        pass


def stella(tmp_path, brain=None):
    brain = brain or FileBrain()
    bus = Bus()
    st = core.Stella({"assistant": {"name": "Stella"}, "debug": {}, "tts": {}}, brain, Spk(), bus=bus)
    st.chats = ChatSession(ChatStore(tmp_path / "chats"), brain, bus=bus)
    st.data_dir = tmp_path / "data"
    return st, brain, bus


def batch_of(tmp_path, files):
    return attachments.prepare(files, tmp_path / "data")


def test_files_go_to_the_brain_the_chat_and_the_page(tmp_path):
    st, brain, bus = stella(tmp_path)
    events = bus.subscribe()
    b = batch_of(tmp_path, [("list.txt", b"milk, eggs")])
    st.respond("what's on it?", 0.0, via="typed", attachments=b.accepted, batch=b.id)
    assert brain.calls == [{"text": "what's on it?", "nudge": "", "files": ["list.txt"]}]
    assert brain.history[0]["content"] == "what's on it?\n[attached: list.txt]"
    user = next(e for e in iter(events.get_nowait, None) if e["type"] == "user")
    assert user["files"] == [{"name": "list.txt", "kind": "text", "size": 10, "mime": "text/plain"}]
    assert user["batch"] == b.id
    msg = st.chats.current()["messages"][0]
    assert msg["files"][0]["name"] == "list.txt" and msg["batch"] == b.id and msg["text"] == "what's on it?"
    # Reopening the chat later: her memory of that turn still says a file was attached
    assert st.chats.store.history(st.chats.active, 12)[0]["content"] == "what's on it?\n[attached: list.txt]"


def test_voice_turns_have_no_files(tmp_path):
    st, brain, bus = stella(tmp_path)
    events = bus.subscribe()
    st.respond("what time is it", 0.0)
    assert brain.calls[0]["files"] == []
    user = next(e for e in iter(events.get_nowait, None) if e["type"] == "user")
    assert "files" not in user and "files" not in st.chats.current()["messages"][0]


def test_the_copy_guard_retry_keeps_the_files(tmp_path):
    st, brain, _ = stella(tmp_path)
    earlier = "Honestly that is the exact same thing I told you a minute ago about the list"
    brain.history = [{"role": "user", "content": "x"}, {"role": "assistant", "content": earlier}]
    brain.replay = earlier
    b = batch_of(tmp_path, [("list.txt", b"milk")])
    st.respond("and this one?", 0.0, via="typed", attachments=b.accepted, batch=b.id)
    assert [c["nudge"] != "" for c in brain.calls] == [False, True]
    assert all(c["files"] == ["list.txt"] for c in brain.calls)


def test_stop_mid_reply_remembers_the_marker_and_saves_the_files(tmp_path):
    st, brain, _ = stella(tmp_path)

    class StopSpk(Spk):
        def say(self, t):
            super().say(t)
            st.interrupt("page")

    st.speaker = StopSpk()
    b = batch_of(tmp_path, [("list.txt", b"milk")])
    st.respond("read this", 0.0, via="typed", attachments=b.accepted, batch=b.id)
    assert brain.history[0]["content"] == "read this\n[attached: list.txt]"
    msgs = st.chats.current()["messages"]
    assert msgs[0]["files"][0]["name"] == "list.txt" and msgs[1].get("cut")


def test_false_alarm_resume_keeps_one_exchange_with_the_marker(tmp_path):
    st, brain, _ = stella(tmp_path)
    b = batch_of(tmp_path, [("list.txt", b"milk")])
    st._turn_user, st._turn_files, st._turn_batch, st._responding = "read this", b.accepted, b.id, True
    brain.history = [{"role": "user", "content": "read this\n[attached: list.txt]"},
                     {"role": "assistant", "content": "Milk..."}]
    st.interrupt("voice")
    info, st.cut_info = st.cut_info, None
    info["full"], info["unspoken"] = "Milk, and that's it.", []
    st.resume(info)
    assert brain.history == [{"role": "user", "content": "read this\n[attached: list.txt]"},
                             {"role": "assistant", "content": "Milk, and that's it."}]
    assert st.chats.current()["messages"][0]["files"][0]["name"] == "list.txt"


def test_regenerate_reads_the_files_back(tmp_path):
    st, brain, _ = stella(tmp_path)
    b = batch_of(tmp_path, [("list.txt", b"milk, eggs")])
    st.respond("what's on it?", 0.0, via="typed", attachments=b.accepted, batch=b.id)
    text, via, files, batch = st.take_regenerate()
    assert (text, via, batch) == ("what's on it?", "typed", b.id)
    assert [a.name for a in files] == ["list.txt"] and "eggs" in files[0].text
    assert brain.history == []                                          # the old reply is gone from her memory
    st.respond(text, 0.0, via=via, attachments=files, batch=batch)
    assert brain.calls[-1]["files"] == ["list.txt"]
    assert len(st.chats.current()["messages"]) == 2


def test_a_file_only_message_titles_the_chat(tmp_path):
    st, brain, _ = stella(tmp_path)
    b = batch_of(tmp_path, [("groceries.txt", b"milk")])
    st.respond("", 0.0, via="typed", attachments=b.accepted, batch=b.id)
    assert brain.history[0]["content"] == "[attached: groceries.txt]"
    assert st.chats.current()["title"] == "Groceries.txt"


def test_switch_model_reports_the_warm_up(tmp_path):
    st, brain, bus = stella(tmp_path)
    events = bus.subscribe()
    result = st.switch_model("gemma3:12b")
    assert result["ok"] and brain.model == "gemma3:12b"
    first = events.get(timeout=1)
    assert first["type"] == "model" and first["warm"] == "warming" and first["model"] == "gemma3:12b"
    brain.warm_state = "ready"
    second = events.get(timeout=2)
    assert second["type"] == "model" and second["warm"] == "ready"
    assert models.saved_pick(tmp_path / "data") == "gemma3:12b"


def test_a_failed_switch_says_why_and_stays_put(tmp_path):
    st, brain, bus = stella(tmp_path)
    events = bus.subscribe()
    brain.set_model = lambda name, warm=True: {"ok": False, "model": "qwen3:8b", "previous": "qwen3:8b",
                                               "reason": "nope isn't installed", "warming": False}
    st.switch_model("nope")
    e = events.get(timeout=1)
    assert e["type"] == "model" and not e["ok"] and "installed" in e["reason"] and brain.model == "qwen3:8b"
    assert models.saved_pick(tmp_path / "data") == ""


def test_text_loop_passes_files_and_switches_between_replies(tmp_path, monkeypatch):
    class Stdin:
        def __iter__(self):
            threading.Event().wait()
            return iter(())

    monkeypatch.setattr(sys, "stdin", Stdin())
    st, brain, _ = stella(tmp_path)
    b = batch_of(tmp_path, [("list.txt", b"milk")])
    events = queue.Queue()
    events.put(("web", WebText("", "phone", b.accepted, b.id)))
    events.put(("model", "gemma3:12b"))
    events.put(("web", WebText("goodbye", "typed", b.accepted, b.id)))   # with files it's a message, not goodbye
    events.put(("eof", None))
    modes.run_text(st, events)
    assert [c["files"] for c in brain.calls] == [["list.txt"], ["list.txt"]]
    assert brain.calls[1]["text"] == "goodbye" and brain.model == "gemma3:12b"
    assert st.chats.current()["messages"][0]["via"] == "phone"


def test_reload_skips_missing_files_and_bad_ids(tmp_path):
    b = batch_of(tmp_path, [("a.txt", b"one"), ("b.txt", b"two")])
    (tmp_path / "data" / "attachments" / b.id / "a.txt").unlink()
    got = attachments.reload(FileBrain(), tmp_path / "data", b.id)
    assert [a.name for a in got] == ["b.txt"]
    assert attachments.reload(FileBrain(), tmp_path / "data", "../x") == []
    assert attachments.discard_batch(tmp_path / "data", "../x") is False
    assert attachments.discard_batch(tmp_path / "data", b.id) and not (tmp_path / "data" / "attachments" / b.id).exists()


def test_page_never_puts_file_or_model_names_into_html():
    """Names come from his files and the LLM server: the page sets them as text, never as markup."""
    import re
    js = (ROOT / "stella" / "web" / "index.html").read_text(encoding="utf-8")
    for line in js.splitlines():
        if "innerHTML" in line:
            assert not re.search(r"\b(c|f|m|x|a|r|name|data)\.(name|reason|note|command|why|fit_note)\b", line), line
            assert "${name}" not in line and "S.model" not in line, line


def test_end_to_end_a_picture_reaches_ollama(tmp_path, ollama, monkeypatch):
    """Upload and send over HTTP, through the text loop and core, into a real Brain: the picture goes to
    Ollama in its images field on that turn only, and the chat shows the file on his message."""
    from stella.brain import Brain

    class Stdin:
        def __iter__(self):
            threading.Event().wait()
            return iter(())

    monkeypatch.setattr(sys, "stdin", Stdin())
    brain = Brain({"base_url": ollama + "/v1", "model": "gemma3:12b", "provider": "ollama", "style_notes": False},
                  {"name": "Stella", "user_name": "Sam"})
    bus, inbox = Bus(), queue.Queue()
    st = core.Stella({"assistant": {"name": "Stella"}, "debug": {}, "tts": {}}, brain, Spk(), bus=bus)
    st.chats = ChatSession(ChatStore(tmp_path / "chats"), brain, bus=bus)
    st.data_dir = tmp_path / "data"
    web = WebServer({"port": free_port()}, bus, inbox, hello=lambda: {}, timers=lambda: [], log=lambda line: None,
                    chats=st.chats)
    web.brain, web.data_dir, web.limits = brain, st.data_dir, attachments.Limits()
    web.start()
    loop = threading.Thread(target=modes.run_text, args=(st, inbox), daemon=True)
    loop.start()
    try:
        OLLAMA["chats"].clear()
        _, batch = upload(web, [("shot.png", png())])
        assert batch["accepted"][0]["send"] is True                      # gemma3 can see
        assert local(web, "POST", "/api/send", {"text": "what is this?", "attachments": batch["id"]})[0] == 200
        deadline = time.monotonic() + 5
        while len(st.chats.current()["messages"]) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        turn = OLLAMA["chats"][-1]["messages"][-1]
        assert turn["role"] == "user" and turn["images"] == [base64.b64encode(png()).decode()]
        assert "[picture: shot.png]" in turn["content"] and "His message:]\n\nwhat is this?" in turn["content"]
        msgs = st.chats.current()["messages"]
        assert msgs[0]["files"][0]["name"] == "shot.png" and msgs[1]["text"] == "A tiny orange square."
        assert brain.history[0]["content"] == "what is this?\n[attached: shot.png]"
        status, headers, body = local(web, "GET", f"/api/attachments/{msgs[0]['batch']}/shot.png")
        assert status == 200 and body == png()
    finally:
        inbox.put(("eof", None))
        loop.join(timeout=3)
        web.stop()
