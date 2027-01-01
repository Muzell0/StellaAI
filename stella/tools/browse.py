"""Read-only web browsing: "Stella, what's on theverge.com?" / "Stella, look up Kokoro TTS and tell me."

Stella opens pages herself in a hidden (headless) Chromium with Playwright, reads them and
answers. It is read-only on purpose:

- she only opens http(s) pages and only sends plain GET requests: no forms, no logins,
  no purchases, nothing typed or clicked on the page
- downloads are refused, pop-up windows are closed, dialogs are dismissed
- pages on this PC or your home network are off limits (unless browse.allow_local is on),
  so a web page can't get her to read your router or your local apps
- every page has a time limit, and she opens at most a few pages for one thing you ask

Setup: pip install playwright, then python -m playwright install chromium (one time).
"""

from __future__ import annotations

import ipaddress
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, quote_plus, unquote, urljoin, urlparse

from . import tool

DEFAULTS = {
    "timeout_seconds": 15,      # longest she waits for one page
    "max_pages": 3,             # pages she may open for one thing you ask
    "max_chars": 4000,          # how much of a page she reads (keeps the LLM's context small)
    "max_results": 5,           # search results she reads out
    "search_url": "https://html.duckduckgo.com/html/?q={query}",
    "allow_local": False,       # True lets her open pages on this PC or your home network
    "screenshot_folder": "",    # empty = screenshots in her data folder
}

INSTALL_HINT = ("web browsing needs Playwright. In Stella's venv run: pip install playwright, "
                "then: python -m playwright install chromium")


class BrowseError(Exception):
    """Something she can say out loud: a refused address, a time-out, the page limit."""


def settings(ctx) -> dict:
    cfg = dict(DEFAULTS)
    cfg.update((ctx.config or {}).get("browse") or {})
    return cfg


# ---------- addresses ----------

def normalize_url(raw: str) -> str:
    """Turns what he said ("theverge.com", "https://x.com/a") into a full http(s) address, or refuses."""
    url = (raw or "").strip().strip("<>\"'")
    if not url:
        raise BrowseError("no address given")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        if ":" in url.split("/")[0] and not re.match(r"^[^:/]+:\d+(/|$)", url):
            raise BrowseError(f"I only open web pages (http or https), not {url.split(':')[0]}: links")
        url = "https://" + url
    parts = urlparse(url)
    if parts.scheme not in ("http", "https"):
        raise BrowseError(f"I only open web pages (http or https), not {parts.scheme}: links")
    if not parts.hostname:
        raise BrowseError(f"that doesn't look like a web address: {raw}")
    if parts.username or parts.password:
        raise BrowseError("I don't open addresses with a login in them")
    return url


def _is_private_ip(ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return (addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved
            or addr.is_multicast or addr.is_unspecified)


def is_local_host(host: str, resolve: bool = True) -> bool:
    """True for this PC or the home network. With resolve, a name is looked up too
    (so a name that points at 192.168.x.x counts as local)."""
    host = (host or "").strip("[]").lower()
    if not host:
        return True
    if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        return True
    if _is_private_ip(host):
        return True
    if not resolve:
        return False
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False   # can't look it up: the browser will fail on it anyway
    return any(_is_private_ip(info[4][0]) for info in infos)


def check_allowed(url: str, cfg: dict) -> str:
    url = normalize_url(url)
    if not cfg.get("allow_local") and is_local_host(urlparse(url).hostname or ""):
        raise BrowseError("I don't open pages on this PC or your home network")
    return url


# ---------- the page limit (per thing he asks) ----------

_pages_lock = threading.Lock()
_pages = {"turn": None, "count": 0}


def take_page(ctx, cfg: dict) -> None:
    """Counts one page for the current request; refuses past browse.max_pages."""
    with _pages_lock:
        if _pages["turn"] != ctx.turn:
            _pages["turn"], _pages["count"] = ctx.turn, 0
        if _pages["count"] >= int(cfg["max_pages"]):
            raise BrowseError(f"I've already opened {cfg['max_pages']} pages for this, so I'll stop there")
        _pages["count"] += 1


# ---------- reading the page ----------

_SKIP = {"script", "style", "noscript", "svg", "template", "iframe", "canvas", "nav", "header",
         "footer", "aside", "form", "button", "select", "option", "head"}
_BLOCK = {"p", "div", "section", "article", "main", "li", "ul", "ol", "br", "tr", "table", "h1", "h2",
          "h3", "h4", "h5", "h6", "blockquote", "pre", "figcaption", "dd", "dt", "hr"}
_VOID = {"br", "hr", "img", "input", "meta", "link", "area", "base", "col", "embed", "source", "track", "wbr"}


class _TextParser(HTMLParser):
    """Pulls readable text out of a page: the <main> or <article> part when there is one,
    without menus, scripts, forms and footers."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self._in_title = False
        self._skip = 0
        self._main = 0
        self.all: list[str] = []
        self.main: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if tag in _VOID:
            if tag in _BLOCK:
                self._add("\n")
            return
        if tag in _SKIP:
            self._skip += 1
        if tag in ("main", "article"):
            self._main += 1
        if tag in _BLOCK:
            self._add("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in _VOID:
            return
        if tag in _SKIP and self._skip:
            self._skip -= 1
        if tag in ("main", "article") and self._main:
            self._main -= 1
        if tag in _BLOCK:
            self._add("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
            return
        self._add(data)

    def _add(self, text: str) -> None:
        if self._skip:
            return
        self.all.append(text)
        if self._main:
            self.main.append(text)


def _tidy(parts: list[str]) -> str:
    text = "".join(parts)
    lines = [re.sub(r"[ \t\r\f\v ]+", " ", line).strip() for line in text.split("\n")]
    out: list[str] = []
    for line in lines:
        if line or (out and out[-1]):
            out.append(line)
    return "\n".join(out).strip()


def page_text(html: str, max_chars: int = 4000) -> tuple[str, str]:
    """(title, readable text) from a page's HTML, cut to max_chars."""
    p = _TextParser()
    p.feed(html or "")
    p.close()
    main = _tidy(p.main)
    text = main if len(main) >= 200 else _tidy(p.all)
    if len(text) > max_chars:
        cut = text[:max_chars]
        space = cut.rfind(" ")
        text = (cut[:space] if space > max_chars * 0.8 else cut).rstrip() + " ... (cut short)"
    return re.sub(r"\s+", " ", p.title).strip(), text


class _LinkParser(HTMLParser):
    """Collects search result links: DuckDuckGo's result__a links, or links inside h2/h3 headings."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[tuple[str, str, bool]] = []   # (title, href, is_ddg_result)
        self._heading = 0
        self._link: Optional[dict] = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("h2", "h3"):
            self._heading += 1
        if tag == "a" and a.get("href"):
            ddg = "result__a" in (a.get("class") or "").split()
            if ddg or self._heading:
                self._link = {"href": a["href"], "text": "", "ddg": ddg}

    def handle_endtag(self, tag):
        if tag in ("h2", "h3") and self._heading:
            self._heading -= 1
        if tag == "a" and self._link is not None:
            title = re.sub(r"\s+", " ", self._link["text"]).strip()
            if title:
                self.results.append((title, self._link["href"], self._link["ddg"]))
            self._link = None

    def handle_data(self, data):
        if self._link is not None:
            self._link["text"] += data


def _unwrap(href: str, base: str) -> str:
    """DuckDuckGo wraps result links in its own redirect (/l/?uddg=...); this gives the real address."""
    full = urljoin(base, href)
    parts = urlparse(full)
    if parts.path.startswith("/l/") and "uddg" in parse_qs(parts.query):
        return unquote(parse_qs(parts.query)["uddg"][0])
    return full


def search_results(html: str, base_url: str, max_results: int = 5) -> list[tuple[str, str]]:
    """(title, address) pairs from a search results page, without the search site's own links."""
    p = _LinkParser()
    p.feed(html or "")
    p.close()
    found = [r for r in p.results if r[2]] or p.results
    own = (urlparse(base_url).hostname or "").lower()
    out: list[tuple[str, str]] = []
    seen = set()
    for title, href, _ in found:
        url = _unwrap(href, base_url)
        host = (urlparse(url).hostname or "").lower()
        if urlparse(url).scheme not in ("http", "https") or not host:
            continue
        if host == own or host.endswith("duckduckgo.com"):
            continue
        if url in seen:
            continue
        seen.add(url)
        out.append((title, url))
        if len(out) >= max_results:
            break
    return out


# ---------- the browser ----------

def _launch(playwright):
    """Starts headless Chromium. A separate function so tests can swap it."""
    return playwright.chromium.launch(headless=True)


def _guard(cfg: dict):
    """Lets through only plain GET requests to web addresses: no form posts, no other schemes,
    and nothing on this PC or the home network (unless allow_local)."""
    allow_local = bool(cfg.get("allow_local"))

    def handle(route):
        req = route.request
        parts = urlparse(req.url)
        if parts.scheme in ("data", "blob") and req.method == "GET":
            return route.continue_()
        if req.method != "GET" or parts.scheme not in ("http", "https"):
            return route.abort()
        if not allow_local and is_local_host(parts.hostname or "", resolve=False):
            return route.abort()
        return route.continue_()
    return handle


def _visit(url: str, cfg: dict, screenshot: Optional[Path] = None) -> dict:
    """Opens one page read-only and returns its final address, title and HTML."""
    try:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import TimeoutError as PlaywrightTimeout
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise BrowseError(INSTALL_HINT)
    timeout_ms = int(float(cfg["timeout_seconds"]) * 1000)
    try:
        with sync_playwright() as p:
            try:
                browser = _launch(p)
            except PlaywrightError as e:
                if "Executable doesn't exist" in str(e) or "playwright install" in str(e):
                    raise BrowseError(INSTALL_HINT)
                raise
            try:
                context = browser.new_context(accept_downloads=False, java_script_enabled=True,
                                              viewport={"width": 1280, "height": 900})
                context.set_default_timeout(timeout_ms)
                context.set_default_navigation_timeout(timeout_ms)
                context.route("**/*", _guard(cfg))
                page = context.new_page()
                # pop-up windows are closed straight away (dialogs are dismissed by default)
                page.on("popup", lambda extra: extra.close())
                response = page.goto(url, wait_until="domcontentloaded")
                try:
                    page.wait_for_load_state("networkidle", timeout=min(timeout_ms, 4000))
                except PlaywrightTimeout:
                    pass   # some pages never go quiet; what's there is enough
                final = page.url
                if not cfg.get("allow_local") and is_local_host(urlparse(final).hostname or ""):
                    raise BrowseError("that page sent me to an address on your home network, so I stopped")
                result = {"url": final, "title": page.title(), "html": page.content(),
                          "status": response.status if response else None}
                if screenshot is not None:
                    screenshot.parent.mkdir(parents=True, exist_ok=True)
                    page.screenshot(path=str(screenshot), full_page=False)
                    result["screenshot"] = str(screenshot)
                context.close()
                return result
            finally:
                browser.close()
    except BrowseError:
        raise
    except PlaywrightTimeout:
        raise BrowseError(f"the page took longer than {cfg['timeout_seconds']} seconds, so I gave up")
    except PlaywrightError as e:
        msg = str(e).splitlines()[0]
        if "net::ERR_" in msg:
            msg = "couldn't load it (" + msg[msg.index("net::ERR_") + 5:].split()[0] + ")"
        raise BrowseError(msg)


def fetch(url: str, cfg: dict, screenshot: Optional[Path] = None) -> dict:
    """Runs the visit in its own thread: Playwright's sync API can't run inside an asyncio loop,
    and this keeps it out of whatever thread Stella is in."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_visit, url, cfg, screenshot).result(timeout=float(cfg["timeout_seconds"]) + 30)


def _shot_path(ctx, cfg: dict, url: str) -> Path:
    folder = cfg.get("screenshot_folder")
    if folder:
        base = Path(folder).expanduser()
    elif ctx.data_dir is not None:
        base = Path(ctx.data_dir) / "screenshots"
    else:
        raise BrowseError("there's nowhere set up to save screenshots (browse.screenshot_folder)")
    host = re.sub(r"[^a-zA-Z0-9.-]+", "-", urlparse(url).hostname or "page").strip("-") or "page"
    return base / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{host}.png"


# ---------- the tools ----------

@tool(
    "read_webpage",
    "Open a web page yourself (hidden, read-only) and read its main text, so you can tell him what's on it "
    "or answer a question about it. Use for 'what's on this page', 'read me this article', 'what does "
    "this site say about X'. Give a full address or a site like theverge.com.",
    {"url": {"type": "string", "description": "The page's address, like theverge.com or https://example.com/post"}},
    required=["url"],
)
def read_webpage(ctx, url: str) -> str:
    cfg = settings(ctx)
    try:
        url = check_allowed(url, cfg)
        take_page(ctx, cfg)
        page = fetch(url, cfg)
    except BrowseError as e:
        return f"error: {e}"
    title, text = page_text(page["html"], int(cfg["max_chars"]))
    if not text:
        return f"The page at {page['url']} ({title or 'no title'}) has no text I can read."
    return f"Page: {title or 'no title'}\nAddress: {page['url']}\n\n{text}"


@tool(
    "web_lookup",
    "Search the web yourself (hidden, read-only) and get the top results' titles and addresses, so you can "
    "answer him. Use when he asks you to look something up and tell him. You can then read one result "
    "with read_webpage. (web_search only opens a search in his own browser.)",
    {"query": {"type": "string", "description": "What to search for"}},
    required=["query"],
)
def web_lookup(ctx, query: str) -> str:
    cfg = settings(ctx)
    query = (query or "").strip()
    if not query:
        return "error: nothing to search for"
    search = str(cfg["search_url"]).replace("{query}", quote_plus(query))
    try:
        search = check_allowed(search, cfg)
        take_page(ctx, cfg)
        page = fetch(search, cfg)
    except BrowseError as e:
        return f"error: {e}"
    results = search_results(page["html"], page["url"], int(cfg["max_results"]))
    if not results:
        return f"No results came back for {query!r} (the search page may have changed or blocked me)."
    lines = [f"Top results for {query!r}:"]
    lines += [f"{i}. {title} ({url})" for i, (title, url) in enumerate(results, 1)]
    return "\n".join(lines)


@tool(
    "screenshot_webpage",
    "Take a picture of a web page (hidden, read-only) and save it on this PC. Use when he asks for a "
    "screenshot of a site or page.",
    {"url": {"type": "string", "description": "The page's address, like github.com/Muzell0"}},
    required=["url"],
)
def screenshot_webpage(ctx, url: str) -> str:
    cfg = settings(ctx)
    try:
        url = check_allowed(url, cfg)
        path = _shot_path(ctx, cfg, url)
        take_page(ctx, cfg)
        page = fetch(url, cfg, screenshot=path)
    except BrowseError as e:
        return f"error: {e}"
    return f"Saved a screenshot of {page['title'] or page['url']} to {page['screenshot']}"
