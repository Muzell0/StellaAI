"""Knowledge sources: indexing, search, read, live refresh, config.local.yaml. Uses a fake vault."""

import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.config import load_config  # noqa: E402
from stella.knowledge import KnowledgeBase, tokenize  # noqa: E402
from stella.tools import ToolBox  # noqa: E402

NOTES = {
    "Home.md": "# Home\n\nThe center of the vault. See [[Roblox with AI]] and [[SSD picks]].\n",
    "AI Finds/Roblox with AI.md": "---\ntags: [roblox]\n---\n# Roblox with AI\n\nRoblox bosses built by "
                                  "prompting. Write prompts like a director's brief: say what happens, "
                                  "when, and how it feels.\n\n## Related\n[[Home]]\n",
    "Setup/SSD picks.md": "# SSD picks\n\nFor gaming, the Crucial P3 Plus 4TB is the budget pick. "
                          "The Samsung 990 Pro is faster but pricier.\n",
    "Setup/Fan orientation.md": "# Fan orientation\n\nTop fans should exhaust, front fans intake.\n",
    ".obsidian/workspace.md": "# should be skipped\n\nroblox ssd fan",
}


@pytest.fixture
def vault(tmp_path):
    for rel, text in NOTES.items():
        p = tmp_path / "Vault" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return tmp_path / "Vault"


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("What are the best Videos about prompting?") == ["best", "video", "prompt"]


def test_index_skips_obsidian_folder(vault):
    kb = KnowledgeBase([{"name": "Test", "path": str(vault)}])
    kb.refresh()
    assert kb.stats() == {"sources": ["Test"], "notes": 4, "folders": 2}
    assert all(".obsidian" not in n.rel for n in kb.notes)


def test_search_ranks_the_right_note(vault):
    kb = KnowledgeBase([{"name": "Test", "path": str(vault)}])
    assert kb.search("which ssd for gaming")[0][0].note.title == "SSD picks"
    assert kb.search("how should I write roblox prompts")[0][0].note.title == "Roblox with AI"
    assert kb.search("fans exhaust")[0][0].note.title == "Fan orientation"
    assert kb.search("quantum chromodynamics") == []


def test_frontmatter_not_indexed(vault):
    kb = KnowledgeBase([{"name": "Test", "path": str(vault)}])
    kb.refresh()
    roblox = next(n for n in kb.notes if n.title == "Roblox with AI")
    assert "tags:" not in roblox.body


def test_new_and_edited_notes_picked_up(vault):
    kb = KnowledgeBase([{"name": "Test", "path": str(vault)}])
    assert kb.search("pizza") == []
    note = vault / "Life" / "Pizza.md"
    note.parent.mkdir()
    note.write_text("# Pizza\n\nBest pizza is from the corner spot.\n", encoding="utf-8")
    assert kb.search("pizza")[0][0].note.title == "Pizza"
    time.sleep(0.01)
    note.write_text("# Pizza\n\nNow it's the place on Main Street.\n", encoding="utf-8")
    os.utime(note, None)
    assert "Main Street" in kb.search("pizza")[0][0].text


def test_notes_tools(vault):
    kb = KnowledgeBase([{"name": "Test", "path": str(vault)}])
    box = ToolBox({}, knowledge=kb)
    out = box.run("search_notes", {"query": "budget ssd"})
    assert 'Note "Setup/SSD picks"' in out and "Crucial P3 Plus" in out
    full = box.run("read_note", {"title": "roblox with ai"})
    assert "director's brief" in full and "Links to: Home" in full
    assert box.run("read_note", {"title": "nope nothing"}).startswith("error")


def test_notes_tools_hidden_without_sources():
    assert "search_notes" not in ToolBox({}).tools
    assert "search_notes" not in ToolBox({}, knowledge=KnowledgeBase([])).tools


def test_missing_folder_is_harmless(tmp_path):
    kb = KnowledgeBase([{"name": "Gone", "path": str(tmp_path / "nope")}])
    assert kb.search("anything") == []


def test_config_local_overrides(tmp_path):
    (tmp_path / "config.yaml").write_text(
        "llm:\n  model: qwen3:8b\n  temperature: 0.7\nknowledge:\n  sources: []\n", encoding="utf-8")
    (tmp_path / "config.local.yaml").write_text(
        "llm:\n  model: qwen3:14b\nknowledge:\n  sources:\n    - name: Mine\n      path: C:/Vault\n", encoding="utf-8")
    cfg = load_config(tmp_path / "config.yaml")
    assert cfg["llm"] == {"model": "qwen3:14b", "temperature": 0.7}      # merged, not replaced
    assert cfg["knowledge"]["sources"] == [{"name": "Mine", "path": "C:/Vault"}]
    assert cfg["web"] == {} and cfg["debug"] == {}                       # every section exists


def test_friendly_error_for_a_broken_config(tmp_path):
    from stella.config import ConfigError
    (tmp_path / "config.yaml").write_text("llm:\n  model: x\n", encoding="utf-8")
    (tmp_path / "config.local.yaml").write_text("tts:\n  engine: chatterbox\n pronounce:\n    Angelo: x\n", encoding="utf-8")
    with pytest.raises(ConfigError) as e:
        load_config(tmp_path / "config.yaml")
    msg = str(e.value)
    assert "config.local.yaml has a formatting problem on line" in msg and "spaces" in msg
