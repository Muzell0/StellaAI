"""Config mistakes that used to fail silently."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.config import load_config  # noqa: E402
from stella.tools import ToolBox  # noqa: E402


def _write(tmp_path, base, local):
    (tmp_path / "config.yaml").write_text(base, encoding="utf-8")
    (tmp_path / "config.local.yaml").write_text(local, encoding="utf-8")
    return load_config(tmp_path / "config.yaml")


def test_section_turned_into_a_value_keeps_the_defaults(tmp_path, capsys):
    cfg = _write(tmp_path, "llm:\n  model: qwen3:8b\n  base_url: http://x\n", "llm: qwen3:14b\n")
    assert cfg["llm"] == {"model": "qwen3:8b", "base_url": "http://x"}
    assert "should be a section" in capsys.readouterr().out


def test_empty_section_keeps_the_defaults(tmp_path, capsys):
    cfg = _write(tmp_path, "llm:\n  model: qwen3:8b\n", "llm:\n  # model: qwen3:14b\n")
    assert cfg["llm"] == {"model": "qwen3:8b"}
    assert capsys.readouterr().out == ""


def test_normal_override_still_works(tmp_path):
    cfg = _write(tmp_path, "llm:\n  model: qwen3:8b\n  temperature: 0.7\n", "llm:\n  model: qwen3:14b\n")
    assert cfg["llm"] == {"model": "qwen3:14b", "temperature": 0.7}


def test_tool_groups_as_a_string(capsys):
    box = ToolBox({"groups": "timers, weather"})
    assert "set_timer" in box.tools and "get_weather" in box.tools
    assert "open_app" not in box.tools
    assert capsys.readouterr().out == ""


def test_unknown_tool_group_is_named(capsys):
    box = ToolBox({"groups": ["timers", "wether"]})
    assert "set_timer" in box.tools
    assert "wether" in capsys.readouterr().out
