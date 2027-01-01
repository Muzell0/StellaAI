"""The chat app's routes on her page: they do what they say, and they sit behind exactly the same checks as
the old ones (this PC with no key, a paired phone with its cookie, nobody else; POSTs need X-Stella and a
matching Origin). Real HTTP on 127.0.0.1, with the caller's address swapped in like tests/test_phone.py."""

import json
import queue
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.chats import ChatSession, ChatStore  # noqa: E402
from stella.web import Bus, WebServer  # noqa: E402
from test_phone import PHONE, TOKEN, free_port, phone, request  # noqa: E402

GETS = ["/api/chats", "/api/chats/search?q=moon", "/markdown.js"]
POSTS = [("/api/chats/new", {}), ("/api/chats/open", None), ("/api/chats/rename", None),
         ("/api/chats/delete", None), ("/api/stop", {}), ("/api/regenerate", {})]


class Brain:
    history, history_turns = [], 12


@pytest.fixture
def app(tmp_path):
    store = ChatStore(tmp_path / "chats")
    session = ChatSession(store, Brain())
    session.record("How far is the moon?", "About 384,000 km.", via="voice")
    stops = []
    bus, inbox = Bus(), queue.Queue()
    web = WebServer({"port": free_port(), "phone_access": True, "phone_token": TOKEN}, bus, inbox,
                    hello=lambda: {"name": "Stella"}, timers=lambda: [], log=lambda line: None,
                    chats=session, on_stop=lambda: stops.append(1))
    web.client_ip = lambda h: h.headers.get("X-Test-IP") or h.client_address[0]
    web.start()
    yield web, inbox, session, stops
    web.stop()


def body_for(path, session):
    if path in ("/api/chats/open", "/api/chats/delete"):
        return {"id": session.active}
    if path == "/api/chats/rename":
        return {"id": session.active, "title": "Space"}
    return {}


def local(web, method, path, body=None, headers=None):
    h = {"X-Stella": "1", **(headers or {})} if method == "POST" else dict(headers or {})
    return request(web, method, path, headers=h, body=body)


# ---------------------------------------------------------------- what they do (this PC)

def test_list_and_search(app):
    web, _, session, _ = app
    status, _, body = local(web, "GET", "/api/chats")
    data = json.loads(body)
    assert status == 200 and data["active"] == session.active
    assert data["chats"][0]["title"] == "How far is the moon" and data["chats"][0]["count"] == 2
    data = json.loads(local(web, "GET", "/api/chats/search?q=384%2C000")[2])
    assert data["results"][0]["id"] == session.active and data["results"][0]["message"] == 2
    assert json.loads(local(web, "GET", "/api/chats/search")[2])["results"] == []


def test_markdown_file_is_served(app):
    web, _, _, _ = app
    status, headers, body = local(web, "GET", "/markdown.js")
    assert status == 200 and headers["content-type"].startswith("text/javascript") and b"renderMarkdown" in body
    assert local(web, "GET", "/web/markdown.js")[0] == 404 and local(web, "GET", "/../web.py")[0] == 404


def test_the_page_works_offline_and_loads_the_renderer(app):
    import re
    web, _, _, _ = app
    html = local(web, "GET", "/")[2].decode()
    assert '<script src="/markdown.js"></script>' in html
    assert not re.search(r"<(script|link|img|iframe)[^>]+(src|href)=[\"']?(https?:)?//", html)   # nothing from the internet
    assert "fonts.googleapis" not in html and "innerHTML = fmt(text)" not in html


def test_actions_are_queued_for_the_main_loop(app):
    web, inbox, session, stops = app
    chat = session.active
    assert local(web, "POST", "/api/chats/new", {})[0] == 200
    assert inbox.get_nowait() == ("chat", {"action": "new"})
    assert local(web, "POST", "/api/chats/open", {"id": chat})[0] == 200
    assert inbox.get_nowait() == ("chat", {"action": "open", "id": chat})
    assert local(web, "POST", "/api/chats/delete", {"id": chat})[0] == 200
    assert inbox.get_nowait() == ("chat", {"action": "delete", "id": chat})
    assert local(web, "POST", "/api/stop", {})[0] == 200 and stops == [1]
    assert inbox.get_nowait() == ("stop", None)
    assert local(web, "POST", "/api/regenerate", {})[0] == 200
    assert inbox.get_nowait() == ("regen", None)
    assert session.active == chat                                     # nothing changed on the web thread


def test_rename_happens_right_away(app):
    web, inbox, session, _ = app
    assert local(web, "POST", "/api/chats/rename", {"id": session.active, "title": "  Space  "})[0] == 200
    assert session.current()["title"] == "Space" and inbox.empty()
    assert local(web, "POST", "/api/chats/rename", {"id": session.active, "title": "   "})[0] == 400


@pytest.mark.parametrize("bad", ["../../etc/passwd", "20990101-000000-aaaaaa", 7, None, "", "x" * 300])
def test_unknown_or_unsafe_ids_are_refused(app, bad):
    web, inbox, _, _ = app
    for path in ("/api/chats/open", "/api/chats/delete", "/api/chats/rename"):
        assert local(web, "POST", path, {"id": bad, "title": "x"})[0] == 404
    assert local(web, "POST", "/api/chats/explode", {})[0] == 404
    assert inbox.empty()


def test_chats_off_means_404_not_a_crash(tmp_path):
    inbox = queue.Queue()
    web = WebServer({"port": free_port()}, Bus(), inbox, hello=lambda: {}, timers=lambda: [])
    web.start()
    try:
        assert request(web, "GET", "/api/chats")[0] == 404
        assert request(web, "POST", "/api/chats/new", headers={"X-Stella": "1"}, body={})[0] == 404
        assert request(web, "POST", "/api/regenerate", headers={"X-Stella": "1"}, body={})[0] == 404
        assert request(web, "POST", "/api/stop", headers={"X-Stella": "1"}, body={})[0] == 200
        assert inbox.get_nowait() == ("stop", None)
    finally:
        web.stop()


def test_a_page_opened_mid_turn_gets_the_chat_and_his_message(app):
    from test_phone import first_event
    web, _, session, _ = app
    web.bus.emit("user", text="and the sun?", via="typed")
    hello = first_event(web, {}, f"127.0.0.1:{web.port}")
    assert hello["chat"]["id"] == session.active and len(hello["chat"]["messages"]) == 2
    assert hello["turn"]["text"] == "and the sun?"
    web.bus.emit("reply", text="Further.", tools=[])
    assert first_event(web, {}, f"127.0.0.1:{web.port}")["turn"] is None


# ---------------------------------------------------------------- the access check

@pytest.mark.parametrize("path", GETS)
def test_unpaired_phone_cant_read(app, path):
    web, _, _, _ = app
    status, _, body = phone(web, "GET", path, cookie=False)
    assert status == 401 and b"moon" not in body.lower() and b"renderMarkdown" not in body


@pytest.mark.parametrize("path, _", POSTS)
def test_unpaired_phone_cant_act(app, path, _):
    web, inbox, session, stops = app
    assert phone(web, "POST", path, cookie=False, body=body_for(path, session))[0] == 401
    assert inbox.empty() and stops == [] and session.current()["title"] == "How far is the moon"


@pytest.mark.parametrize("path", GETS)
def test_paired_phone_can_read(app, path):
    web, _, _, _ = app
    assert phone(web, "GET", path)[0] == 200


@pytest.mark.parametrize("path, _", POSTS)
def test_paired_phone_can_act(app, path, _):
    web, inbox, session, stops = app
    assert phone(web, "POST", path, body=body_for(path, session))[0] == 200
    if path == "/api/chats/rename":
        assert session.current()["title"] == "Space"
    else:
        assert not inbox.empty()


@pytest.mark.parametrize("path, _", POSTS)
def test_posts_still_need_the_header_and_origin(app, path, _):
    web, inbox, session, stops = app
    body = body_for(path, session)
    assert phone(web, "POST", path, headers={"X-Stella": "0"}, body=body)[0] == 403
    assert phone(web, "POST", path, headers={"Origin": "https://evil.example"}, body=body)[0] == 403
    assert request(web, "POST", path, body=body)[0] == 403                                   # this PC, no header
    assert request(web, "POST", path, headers={"X-Stella": "1", "Origin": "https://evil.example"},
                   body=body)[0] == 403
    assert inbox.empty() and stops == [] and session.current()["title"] == "How far is the moon"


@pytest.mark.parametrize("ip", ["192.168.1.50", "8.8.8.8"])
def test_strangers_are_refused_everywhere(app, ip):
    web, inbox, session, _ = app
    for path in GETS:
        assert phone(web, "GET", path, ip=ip)[0] == 403
    for path, _ in POSTS:
        assert phone(web, "POST", path, ip=ip, body=body_for(path, session))[0] == 403
    assert inbox.empty()


def test_phone_messages_are_marked_as_phone(app):
    web, inbox, _, _ = app
    assert phone(web, "POST", "/api/send", body={"text": "from the couch"})[0] == 200
    kind, text = inbox.get_nowait()
    assert (kind, text, text.via) == ("web", "from the couch", "phone")
    assert local(web, "POST", "/api/send", {"text": "at the desk"})[0] == 200
    assert inbox.get_nowait()[1].via == "typed"
    assert PHONE.startswith("100.") and time.time()
