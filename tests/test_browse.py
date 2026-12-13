"""The read-only browse tools. Everything runs on saved pages in tests/fixtures/browse, never live sites.

The first part needs no browser (address checks, reading text, search results, the page limit,
the tools with the browser swapped out). The last part opens the saved pages in real headless
Chromium from a tiny server on this PC, and is skipped if Playwright's Chromium isn't installed.
"""

import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.tools import ToolBox, ToolContext  # noqa: E402
from stella.tools import browse  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "browse"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def fresh_page_count():
    browse._pages.update(turn=None, count=0)
    yield


# ---------- addresses ----------

@pytest.mark.parametrize("raw, want", [
    ("theverge.com", "https://theverge.com"),
    ("https://example.com/a?b=1", "https://example.com/a?b=1"),
    ("http://example.com", "http://example.com"),
    ("  <https://example.com/x>  ", "https://example.com/x"),
    ("example.com:8080/page", "https://example.com:8080/page"),
])
def test_addresses_are_tidied(raw, want):
    assert browse.normalize_url(raw) == want


@pytest.mark.parametrize("raw", ["", "file:///C:/Users/angelo/secrets.txt", "javascript:alert(1)",
                                 "mailto:someone@example.com", "ftp://example.com/x",
                                 "https://user:pass@example.com/"])
def test_bad_addresses_are_refused(raw):
    with pytest.raises(browse.BrowseError):
        browse.normalize_url(raw)


@pytest.mark.parametrize("url", ["http://localhost:8765", "http://127.0.0.1/", "http://192.168.1.1/admin",
                                 "http://10.0.0.5", "http://[::1]/", "http://router.local/",
                                 "http://169.254.169.254/latest"])
def test_home_network_is_off_limits(url):
    with pytest.raises(browse.BrowseError, match="home network"):
        browse.check_allowed(url, dict(browse.DEFAULTS))


def test_home_network_allowed_when_turned_on():
    cfg = dict(browse.DEFAULTS, allow_local=True)
    assert browse.check_allowed("http://127.0.0.1:9000/x", cfg) == "http://127.0.0.1:9000/x"


# ---------- reading a page ----------

def test_page_text_reads_the_article_and_skips_the_rest():
    title, text = browse.page_text(fixture("article.html"))
    assert title == "Kokoro TTS: a small voice that sounds big"
    assert "82 million parameter" in text
    assert "Small enough for 8 GB cards" in text
    for junk in ("should never show up", "Log in", "Sponsored", "Subscribe", "Copyright", "font-family"):
        assert junk not in text


def test_page_text_is_cut_to_size():
    _, text = browse.page_text(fixture("article.html"), max_chars=120)
    assert len(text) <= 120 + len(" ... (cut short)")
    assert text.endswith("(cut short)")


def test_page_text_without_main_reads_the_body():
    title, text = browse.page_text("<html><head><title>T</title></head><body><p>Just a paragraph.</p>"
                                   "<script>nope()</script></body></html>")
    assert (title, text) == ("T", "Just a paragraph.")


# ---------- search results ----------

def test_duckduckgo_results_are_unwrapped():
    results = browse.search_results(fixture("ddg.html"), "https://html.duckduckgo.com/html/?q=kokoro")
    assert results == [
        ("hexgrad/kokoro on GitHub", "https://github.com/hexgrad/kokoro"),
        ("Kokoro-82M on Hugging Face", "https://huggingface.co/hexgrad/Kokoro-82M"),
        ("A review of Kokoro TTS", "https://example.org/kokoro-review"),
    ]


def test_other_search_pages_use_heading_links_and_skip_their_own():
    results = browse.search_results(fixture("plain-results.html"), "https://search.example/?q=x")
    assert results == [("First result", "https://www.example.com/one"),
                       ("Second result", "https://www.example.net/two")]


def test_results_are_capped():
    assert len(browse.search_results(fixture("ddg.html"), "https://html.duckduckgo.com/html/", 2)) == 2


# ---------- the page limit ----------

def test_page_limit_is_per_request():
    ctx = ToolContext(turn=1)
    cfg = dict(browse.DEFAULTS, max_pages=2)
    browse.take_page(ctx, cfg)
    browse.take_page(ctx, cfg)
    with pytest.raises(browse.BrowseError, match="already opened 2 pages"):
        browse.take_page(ctx, cfg)
    ctx.turn = 2   # he asked something new
    browse.take_page(ctx, cfg)


# ---------- the tools, with the browser swapped out ----------

@pytest.fixture
def fake_fetch(monkeypatch):
    calls = []
    pages = {}

    def fake(url, cfg, screenshot=None):
        calls.append((url, screenshot))
        html = pages.get(url, "<html><head><title>Empty</title></head><body></body></html>")
        result = {"url": url, "title": "Fake " + url, "html": html, "status": 200}
        if screenshot is not None:
            result["screenshot"] = str(screenshot)
        return result

    monkeypatch.setattr(browse, "fetch", fake)
    return calls, pages


def test_browse_tools_are_registered_in_their_own_group():
    box = ToolBox({"groups": ["browse"]})
    assert {s["function"]["name"] for s in box.schemas()} == {"read_webpage", "web_lookup", "screenshot_webpage"}
    assert "read_webpage" not in {s["function"]["name"] for s in ToolBox({"groups": ["timers"]}).schemas()}


def test_read_webpage(fake_fetch):
    calls, pages = fake_fetch
    pages["https://news.example/kokoro"] = fixture("article.html")
    box = ToolBox({"groups": ["browse"]})
    out = box.run("read_webpage", {"url": "news.example/kokoro"})
    assert out.startswith("Page: Kokoro TTS")
    assert "Address: https://news.example/kokoro" in out
    assert "82 million parameter" in out
    assert calls == [("https://news.example/kokoro", None)]


def test_read_webpage_refuses_without_opening_anything(fake_fetch):
    calls, _ = fake_fetch
    box = ToolBox({"groups": ["browse"]})
    assert box.run("read_webpage", {"url": "http://192.168.0.1"}).startswith("error: I don't open pages on this PC")
    assert box.run("read_webpage", {"url": "file:///etc/passwd"}).startswith("error: I only open web pages")
    assert calls == []


def test_web_lookup_builds_the_search_and_lists_results(fake_fetch):
    calls, pages = fake_fetch
    search = "https://html.duckduckgo.com/html/?q=kokoro+tts"
    pages[search] = fixture("ddg.html")
    box = ToolBox({"groups": ["browse"]})
    out = box.run("web_lookup", {"query": "kokoro tts"})
    assert calls[0][0] == search
    assert out.splitlines()[0] == "Top results for 'kokoro tts':"
    assert "1. hexgrad/kokoro on GitHub (https://github.com/hexgrad/kokoro)" in out
    assert box.run("web_lookup", {"query": "  "}) == "error: nothing to search for"


def test_web_lookup_uses_the_search_page_from_config(fake_fetch):
    calls, pages = fake_fetch
    pages["https://search.example/?q=x"] = fixture("plain-results.html")
    box = ToolBox({"groups": ["browse"], "browse": {"search_url": "https://search.example/?q={query}"}})
    assert "1. First result (https://www.example.com/one)" in box.run("web_lookup", {"query": "x"})


def test_screenshot_goes_in_the_data_folder(fake_fetch, tmp_path):
    calls, _ = fake_fetch
    box = ToolBox({"groups": ["browse"]}, data_dir=tmp_path)
    out = box.run("screenshot_webpage", {"url": "github.com/Muzell0"})
    shot = Path(calls[0][1])
    assert shot.parent == tmp_path / "screenshots"
    assert shot.name.endswith("_github.com.png")
    assert out == f"Saved a screenshot of Fake https://github.com/Muzell0 to {shot}"


def test_screenshot_needs_somewhere_to_save(fake_fetch):
    box = ToolBox({"groups": ["browse"]})   # no data folder, no screenshot_folder
    assert "nowhere set up to save screenshots" in box.run("screenshot_webpage", {"url": "example.com"})


def test_tools_stop_at_the_page_limit(fake_fetch):
    calls, _ = fake_fetch
    box = ToolBox({"groups": ["browse"], "browse": {"max_pages": 2}})
    box.ctx.turn = 7
    assert not box.run("read_webpage", {"url": "a.example"}).startswith("error")
    assert not box.run("read_webpage", {"url": "b.example"}).startswith("error")
    assert "already opened 2 pages" in box.run("read_webpage", {"url": "c.example"})
    assert len(calls) == 2


def test_missing_playwright_gives_the_install_steps(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_playwright(name, *args, **kwargs):
        if name.startswith("playwright"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_playwright)
    box = ToolBox({"groups": ["browse"]})
    out = box.run("read_webpage", {"url": "example.com"})
    assert out == "error: " + browse.INSTALL_HINT


# ---------- real headless Chromium on saved pages ----------

class _Site(BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *args):
        pass

    def _record(self):
        _Site.seen.append((self.command, self.path))

    def do_GET(self):
        self._record()
        name = self.path.split("?")[0].strip("/") or "article.html"
        if name == "download.bin":
            self.send_response(200)
            self.send_header("content-type", "application/octet-stream")
            self.end_headers()
            self.wfile.write(b"x" * 10)
            return
        if name == "slow.html":
            import time
            time.sleep(5)
        path = FIXTURES / name
        if not path.is_file():
            self.send_response(404)
            self.end_headers()
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("content-type", "text/html; charset=utf-8")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self._record()
        self.send_response(200)
        self.end_headers()


@pytest.fixture(scope="module")
def site():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture(scope="module")
def chromium():
    """Skips the browser tests when Playwright or its Chromium isn't installed."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        pytest.skip("Playwright isn't installed (pip install playwright)")
    try:
        with sync_playwright() as p:
            browse._launch(p).close()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Chromium isn't available (python -m playwright install chromium): {str(e).splitlines()[0]}")


def local_box(tmp_path=None, **browse_cfg):
    cfg = {"allow_local": True, "timeout_seconds": 3, "max_pages": 5, **browse_cfg}
    return ToolBox({"groups": ["browse"], "browse": cfg}, data_dir=tmp_path)


def test_browser_reads_a_saved_page(chromium, site):
    out = local_box().run("read_webpage", {"url": f"{site}/article.html"})
    assert out.startswith("Page: Kokoro TTS: a small voice that sounds big")
    assert "82 million parameter" in out
    assert "Sponsored" not in out


def test_browser_searches_a_saved_results_page(chromium, site):
    box = local_box(search_url=f"{site}/ddg.html?q={{query}}")
    out = box.run("web_lookup", {"query": "kokoro"})
    assert "1. hexgrad/kokoro on GitHub (https://github.com/hexgrad/kokoro)" in out
    assert "3. A review of Kokoro TTS (https://example.org/kokoro-review)" in out


def test_browser_takes_a_screenshot(chromium, site, tmp_path):
    out = local_box(tmp_path).run("screenshot_webpage", {"url": f"{site}/article.html"})
    shots = list((tmp_path / "screenshots").glob("*.png"))
    assert len(shots) == 1 and shots[0].stat().st_size > 1000
    assert out.endswith(str(shots[0]))


def test_browser_never_sends_forms_or_downloads(chromium, site, tmp_path):
    _Site.seen.clear()
    local_box(tmp_path).run("read_webpage", {"url": f"{site}/form.html"})
    assert ("GET", "/form.html") in _Site.seen
    assert not [s for s in _Site.seen if s[0] != "GET"]          # the form and the fetch POST were blocked
    assert not list(tmp_path.rglob("download.bin"))


def test_browser_gives_up_on_a_slow_page(chromium, site):
    out = local_box(timeout_seconds=1).run("read_webpage", {"url": f"{site}/slow.html"})
    assert out.startswith("error: ") and ("longer than 1 seconds" in out or "couldn't load" in out)


def test_browser_refuses_local_pages_by_default(chromium, site):
    out = ToolBox({"groups": ["browse"]}).run("read_webpage", {"url": f"{site}/article.html"})
    assert out == "error: I don't open pages on this PC or your home network"
