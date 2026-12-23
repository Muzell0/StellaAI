"""Facts about him: remember / forget / list, the file they live in, the cap, and how they reach
her prompt. Plain Python only: no Ollama, no extra packages."""

import importlib
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.memory import FactStore, Memory, clean_fact  # noqa: E402
from stella.tools import ToolBox  # noqa: E402


@pytest.fixture
def store(tmp_path):
    return FactStore(tmp_path / "data" / "facts.md", max_facts=5)


def box_for(store):
    return ToolBox({}, memory=Memory(None, None, facts=store))


def load_brain_module():
    """stella.brain, even on a machine without httpx (the brain only needs it to actually talk to Ollama,
    and these tests never do). The stand-in is removed again so other test files see the real thing."""
    try:
        import httpx  # noqa: F401
        return importlib.import_module("stella.brain")
    except ModuleNotFoundError:
        pass
    stub = types.ModuleType("httpx")
    stub.Client = lambda *a, **k: None
    stub.Timeout = lambda *a, **k: None
    sys.modules["httpx"] = stub
    try:
        sys.modules.pop("stella.brain", None)
        return importlib.import_module("stella.brain")
    finally:
        sys.modules.pop("httpx", None)
        sys.modules.pop("stella.brain", None)


# ---------- the store ----------

def test_clean_fact():
    assert clean_fact("remember that I lift on mondays") == "I lift on mondays."
    assert clean_fact("  - he lifts on Mondays  ") == "He lifts on Mondays."
    assert clean_fact("His dog is Biscuit!") == "His dog is Biscuit!"


def test_remember_list_and_forget(store):
    assert store.add("He lifts on Mondays.") == "added"
    assert store.add("His dog at his parents' house is Biscuit") == "added"
    assert store.add("he lifts on mondays") == "already"                 # no duplicates
    assert store.all() == ["He lifts on Mondays.", "His dog at his parents' house is Biscuit."]
    assert store.forget("the thing about mondays") == ["He lifts on Mondays."]
    assert store.all() == ["His dog at his parents' house is Biscuit."]


def test_file_is_a_readable_list_he_can_edit(store):
    store.add("He lifts on Mondays.")
    text = store.path.read_text(encoding="utf-8")
    assert text.startswith("# What Stella remembers about you") and text.endswith("- He lifts on Mondays.\n")
    # He edits it by hand (while she's running): she picks it up without a restart.
    store.path.write_text(text + "- He takes his coffee black.\n* His best friend is Alex.\nnot a fact line\n",
                          encoding="utf-8")
    assert store.all() == ["He lifts on Mondays.", "He takes his coffee black.", "His best friend is Alex."]


def test_replacing_an_old_fact(store):
    store.add("He lifts on Mondays.")
    store.add("His dog is Biscuit.")
    assert store.add("He lifts on Tuesdays now.", replaces="lifts on Mondays") == "He lifts on Mondays."
    assert store.all() == ["His dog is Biscuit.", "He lifts on Tuesdays now."]


def test_cap_and_length_limits(store):
    for i in range(5):
        store.add(f"Fact number {i} about him.")
    with pytest.raises(ValueError, match="full"):
        store.add("One too many.")
    assert len(store.all()) == 5
    with pytest.raises(ValueError, match="too long"):
        FactStore(store.path.with_name("other.md")).add("word " * 60)
    with pytest.raises(ValueError):
        store.add("   ")


def test_forget_needs_one_clear_match(store):
    store.add("He lifts on Mondays.")
    store.add("He lifts on Thursdays too.")
    with pytest.raises(LookupError) as tie:
        store.forget("lifting")
    assert len(tie.value.args[0]) == 2                       # both match: ask him which
    with pytest.raises(LookupError):
        store.forget("pizza")
    assert len(store.all()) == 2


def test_forget_all_keeps_a_backup(store):
    store.add("He lifts on Mondays.")
    store.add("His dog is Biscuit.")
    assert len(store.forget("all")) == 2
    assert store.all() == []
    assert "- His dog is Biscuit." in store.path.with_name("facts.bak.md").read_text(encoding="utf-8")


def test_missing_file_is_just_empty(tmp_path):
    s = FactStore(tmp_path / "nope" / "facts.md")
    assert s.all() == [] and s.prompt_block("Sam") == ""
    assert not (tmp_path / "nope").exists()                   # reading never creates anything


# ---------- the tools ----------

def test_tools_show_up_only_when_facts_are_on(store):
    assert {"remember_fact", "forget_fact", "list_facts"} <= set(box_for(store).tools)
    assert "remember_fact" not in ToolBox({}, memory=Memory(None, None)).tools
    assert "remember_fact" not in ToolBox({}).tools


def test_tools_end_to_end(store):
    box = box_for(store)
    assert box.run("list_facts", {}).startswith("You don't have any facts")
    assert box.run("remember_fact", {"fact": "He lifts on Mondays."}).startswith("Remembered")
    assert box.run("remember_fact", {"fact": "he lifts on mondays"}).startswith("You already remember")
    out = box.run("remember_fact", {"fact": "He lifts on Tuesdays now.", "replaces": "Mondays"})
    assert out.startswith("Updated") and "He lifts on Mondays." in out
    box.run("remember_fact", {"fact": "His dog is Biscuit."})
    listed = box.run("list_facts", {})
    assert "2 things" in listed and "Tuesdays" in listed and "Biscuit" in listed
    assert box.run("forget_fact", {"which": "pizza"}).startswith("error")
    assert box.run("forget_fact", {"which": "the dog"}).startswith("Forgot: His dog is Biscuit.")
    assert store.all() == ["He lifts on Tuesdays now."]
    assert box.run("remember_fact", {"fact": "x" * 400}).startswith("error")


def test_full_memory_tells_her_to_ask(store):
    box = box_for(store)
    for i in range(5):
        box.run("remember_fact", {"fact": f"Fact {i}."})
    out = box.run("remember_fact", {"fact": "Number six."})
    assert out.startswith("error") and "forget" in out


# ---------- her prompt ----------

def test_prompt_block_is_compact_and_capped(store):
    assert store.prompt_block("Sam") == ""
    store.add("He lifts on Mondays.")
    store.add("His dog is Biscuit.")
    block = store.prompt_block("Sam")
    assert block.splitlines() == [block.splitlines()[0], "- He lifts on Mondays.", "- His dog is Biscuit."]
    assert block.startswith("Things Sam asked you to remember")
    # A hand-edited file with way too many lines only puts the first max_facts into the prompt.
    store.path.write_text("".join(f"- Fact {i}.\n" for i in range(50)), encoding="utf-8")
    assert len(store.prompt_block().splitlines()) == 1 + 5


def test_facts_reach_her_system_prompt(store):
    brain_mod = load_brain_module()
    brain = brain_mod.Brain({"base_url": "http://127.0.0.1:9/v1", "provider": "ollama"},
                            {"name": "Stella", "user_name": "Sam", "about_file": "nope.md"})
    without = brain._system_prompt()
    assert "asked you to remember" not in without

    brain.facts = store
    assert brain._system_prompt() == without                  # no facts yet: prompt unchanged
    store.add("He lifts on Mondays.")
    prompt = brain._system_prompt()
    assert "Things Sam asked you to remember" in prompt and "- He lifts on Mondays." in prompt
    # Facts go at the very end (before the /no_think switch), so everything above stays cached.
    assert prompt.startswith(without.removesuffix("\n/no_think"))
    assert prompt.endswith("- He lifts on Mondays.\n/no_think")
