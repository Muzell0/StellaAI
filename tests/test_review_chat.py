"""Reading back tonight's chat so she can sum it up or save it as a note."""

import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.memory import ConversationLog, Memory, VaultWriter  # noqa: E402
from stella.tools import ToolBox  # noqa: E402


def _log(tmp_path):
    return ConversationLog(tmp_path / "conv", user="Angelo")


def test_session_is_the_latest_sitting(tmp_path):
    log = _log(tmp_path)
    now = time.time()
    log.add("morning: plan leg day", "Squats first.", when=now - 10 * 3600)
    log.add("tonight: NAS drives?", "Two 8TB drives.", when=now - 50 * 60)
    log.add("and the case?", "The Jonsbo N3.", when=now - 10 * 60)
    got = log.session(2.0, now=now)
    assert [t["user"] for t in got] == ["tonight: NAS drives?", "and the case?"]
    assert log.session(0.1, now=now) == []                                  # last one was 10 minutes ago
    assert len(log.turns_since(now - 11 * 3600, now)) == 3


def test_session_runs_past_midnight(tmp_path):
    log = _log(tmp_path)
    midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    before = (midnight - timedelta(minutes=20)).timestamp()
    after = (midnight + timedelta(minutes=10)).timestamp()
    log.add("late plan", "Sleep soon.", when=before)
    log.add("one more thing", "Sure.", when=after)
    got = log.session(2.0, now=after + 60)
    assert [t["user"] for t in got] == ["late plan", "one more thing"]


def test_review_chat_tool(tmp_path):
    log = _log(tmp_path)
    now = time.time()
    log.add("old topic from yesterday", "ok", when=now - 30 * 3600)
    log.add("should I get the 4080 laptop?", "Yes, if it's under 1,600.", when=now - 20 * 60)
    log.add("remind me what we said", "The 4080 one.", when=now - 5 * 60)
    box = ToolBox({}, memory=Memory(log, None))
    assert "review_chat" in box.tools
    out = box.run("review_chat", {})
    assert out.startswith("2 exchanges in this sitting")
    assert "4080 laptop" in out and "old topic" not in out
    assert "Summarize" in out
    assert "old topic" in box.run("review_chat", {"which": "36 hours"})
    assert box.run("review_chat", {"which": "banana"}).startswith("error")


def test_review_chat_today_and_empty(tmp_path):
    log = _log(tmp_path)
    box = ToolBox({}, memory=Memory(log, None))
    assert "Nothing in the log" in box.run("review_chat", {"which": "today"})
    log.add("hello", "hi")
    assert "1 exchange in today" in box.run("review_chat", {"which": "today"})


def test_review_chat_keeps_the_end_of_a_long_night(tmp_path):
    log = _log(tmp_path)
    now = time.time()
    for i in range(40):
        log.add(f"message {i} " + "word " * 80, "reply " * 80, when=now - (40 - i) * 60)
    out = ToolBox({}, memory=Memory(log, None)).run("review_chat", {})
    assert "message 39" in out and "message 0 " not in out
    assert "left out" in out
    assert len(out) < 9000


def test_review_chat_hidden_without_a_log(tmp_path):
    assert "review_chat" not in ToolBox({}, memory=Memory(None, None)).tools
    assert "review_chat" not in ToolBox({}).tools


def test_save_tonights_chat_when_he_asked(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    log = _log(tmp_path)
    log.add("NAS plan: two 8TB drives", "Got it.", when=time.time() - 60)
    box = ToolBox({}, memory=Memory(log, VaultWriter(vault), "ask"))
    box.ctx.last_user_text = "save tonight's chat as a note"
    assert "NAS plan" in box.run("review_chat", {})
    out = box.run("save_to_vault", {"title": "Tonight's chat", "content": "- NAS: two 8TB drives"})
    assert out.startswith("Saved")
    assert len(list((vault / "Stella").glob("*Tonight*.md"))) == 1
