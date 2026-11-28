"""Memory: the conversation log, resuming, searching it, and saving to the vault (ask/auto/off)."""

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.memory import ConversationLog, Memory, VaultWriter, asked_to_save, is_yes, safe_title  # noqa: E402
from stella.tools import ToolBox  # noqa: E402


@pytest.fixture
def vault(tmp_path):
    v = tmp_path / "Vault"
    (v / "Setup").mkdir(parents=True)
    (v / "Setup" / "NAS.md").write_text("# NAS\n\nZettlab D4 build.\n", encoding="utf-8")
    return v


def say(box, text):
    """Pretend he said something (what the brain does before each reply)."""
    box.ctx.last_user_text = text
    box.ctx.turn += 1


def test_log_writes_readable_transcript_and_searches_it(tmp_path):
    log = ConversationLog(tmp_path / "conv", user="Angelo")
    log.add("I think I'm going with the 12TB drive for the NAS", "Solid. Start with one, add the second later.")
    log.add("what's two plus two", "Four.")
    day = time.strftime("%Y-%m-%d")
    md = (tmp_path / "conv" / f"{day}.md").read_text(encoding="utf-8")
    assert "**Angelo:** I think I'm going with the 12TB drive" in md and "**Stella:** Four." in md
    box = ToolBox({}, memory=Memory(log, None))
    out = box.run("search_conversations", {"query": "NAS drive"})
    assert "12TB" in out and out.startswith("[1] ")


def test_resume_only_if_recent(tmp_path):
    log = ConversationLog(tmp_path / "conv")
    log.add("old question", "old answer", when=time.time() - 10 * 3600)
    assert log.recent(6, 6) == []                                   # 10h ago: start fresh
    log.add("new question", "new answer")
    hist = log.recent(6, 6)
    assert hist[-2:] == [{"role": "user", "content": "new question"}, {"role": "assistant", "content": "new answer"}]


def test_writer_only_creates_new_notes_in_her_folder(vault):
    w = VaultWriter(vault, folder="Stella")
    p1 = w.save("NAS drive plan", "- Start with one 12TB drive\n- Add the second later", ["nas", "Home Lab"])
    p2 = w.save("NAS drive plan", "second version")
    assert p1.parent == vault / "Stella" and p2 != p1 and p1.exists() and p2.exists()   # never overwrites
    text = p1.read_text(encoding="utf-8")
    assert "type: stella-note" in text and "tags: [stella, nas, home-lab]" in text and "Part of [[Stella]]" in text
    hub = (vault / "Stella" / "Stella.md").read_text(encoding="utf-8")
    assert f"[[{p1.stem}]]" in hub and f"[[{p2.stem}]]" in hub
    assert (vault / "Setup" / "NAS.md").read_text(encoding="utf-8") == "# NAS\n\nZettlab D4 build.\n"  # untouched


def test_writer_cant_be_tricked_out_of_its_folder(vault):
    w = VaultWriter(vault, folder="Stella")
    p = w.save("../../Setup/NAS", "overwrite attempt")
    assert p.parent == vault / "Stella"
    assert safe_title('a/b\\c:d*e?"f<g>h|i') == "a b c d e f g h i"
    sneaky = VaultWriter(vault, folder="..")
    assert sneaky.dir == vault / "Stella"                     # ".." can't climb out of the vault


def test_ask_mode_needs_a_real_yes(vault, tmp_path):
    mem = Memory(ConversationLog(tmp_path / "conv"), VaultWriter(vault), "ask")
    box = ToolBox({}, memory=mem)
    assert {"save_to_vault", "confirm_vault_save", "search_conversations"} <= set(box.tools)
    say(box, "I'm thinking I'll do leg day on Mondays from now on")
    out = box.run("save_to_vault", {"title": "Leg day", "content": "- Leg day is Monday"})
    assert "Not saved yet" in out and not (vault / "Stella").exists()
    say(box, "no, don't bother")
    assert box.run("confirm_vault_save", {}).startswith("error")    # he said no
    assert not (vault / "Stella").exists()
    say(box, "yeah save it")
    assert box.run("confirm_vault_save", {}).startswith("error")    # too late: that proposal expired
    say(box, "I'm doing leg day on Mondays")
    box.run("save_to_vault", {"title": "Leg day", "content": "- Leg day is Monday"})
    say(box, "yeah go ahead")
    assert box.run("confirm_vault_save", {}).startswith("Saved as")
    assert len(list((vault / "Stella").glob("* Leg day.md"))) == 1


def test_ask_mode_skips_the_question_when_he_asked(vault, tmp_path):
    box = ToolBox({}, memory=Memory(None, VaultWriter(vault), "ask"))
    say(box, "remember that my EMT class moved to Thursdays, save it to my vault")
    assert "Saved" in box.run("save_to_vault", {"title": "EMT class day", "content": "- Thursdays now"})


def test_auto_and_off_modes(vault, tmp_path):
    auto = ToolBox({}, memory=Memory(None, VaultWriter(vault), "auto"))
    assert "confirm_vault_save" not in auto.tools and "search_conversations" not in auto.tools
    say(auto, "the Den is getting a new mod team next week")
    assert "Saved" in auto.run("save_to_vault", {"title": "New mod team", "content": "- Next week"})
    off = ToolBox({}, memory=Memory(ConversationLog(tmp_path / "c"), VaultWriter(vault), "off"))
    assert "save_to_vault" not in off.tools and "search_conversations" in off.tools
    assert "save_to_vault" not in ToolBox({}).tools                    # no memory at all


def test_yes_no_detection():
    assert is_yes("yeah go for it") and is_yes("sure") and is_yes("ok")
    assert not is_yes("no") and not is_yes("nah don't") and not is_yes("what's the weather")
    assert asked_to_save("save that to my vault") and asked_to_save("remember this")
    assert not asked_to_save("what time is it") and not asked_to_save("don't save that")


def test_writer_never_creates_a_missing_vault(tmp_path):
    with pytest.raises(ValueError, match="doesn't exist"):
        VaultWriter(tmp_path / "not" / "a" / "vault")
    assert not (tmp_path / "not").exists()
