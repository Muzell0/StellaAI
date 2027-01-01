"""Tools: things Stella can actually DO.

How it works:
1. Each tool is a normal Python function registered with @tool(...), which gives it a name,
   a description, and a JSON schema for its arguments.
2. The brain sends those schemas to the LLM along with your message.
3. If the LLM decides a tool is needed, it replies with a "tool call" (a name plus arguments)
   instead of talking. Stella runs the function and sends the result back.
4. The LLM then turns the result into a normal spoken answer.

Safety: tools only do specific, limited things. Nothing here lets the LLM run arbitrary
commands on your PC. Apps open only from your Start Menu / desktop shortcuts (or aliases you
set in config.yaml), and websites only open as http(s) links.

Adding a tool: make a new file in this folder, write a function with @tool, and add the module
name to TOOL_MODULES below.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

TOOL_MODULES = ["timers", "alarms", "apps", "system", "media", "notes", "memory", "pulsar", "browse", "weather"]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable[..., str]
    group: str


_REGISTRY: dict[str, Tool] = {}


def tool(name: str, description: str, properties: dict | None = None, required: list[str] | None = None,
         group: str | None = None):
    """Decorator that registers a function as a tool. The function gets (ctx, **arguments).
    The tool's group (what tools.groups in config.yaml turns on or off) is its file's name,
    unless `group` says otherwise (alarms live with the timers, for example)."""
    def wrap(func):
        tool_group = group or func.__module__.rsplit(".", 1)[-1]
        _REGISTRY[name] = Tool(
            name=name,
            description=description,
            parameters={"type": "object", "properties": properties or {}, "required": required or []},
            func=func,
            group=tool_group,
        )
        return func
    return wrap


@dataclass
class ToolContext:
    """What tools can use: settings, and a way to make Stella speak later (timers, alarms)."""
    config: dict = field(default_factory=dict)
    announce: Callable[[str], None] = lambda text: print(f"\n[{text}]")
    knowledge: Optional[Any] = None   # KnowledgeBase for the notes tools (None = no notes connected)
    memory: Optional[Any] = None      # stella.memory.Memory: past conversations + vault saves
    last_user_text: str = ""          # what he just said (the vault-save "yes" check reads this)
    turn: int = 0                     # counts his messages
    data_dir: Optional[Path] = None   # where tools keep small private files (her data folder, stella/paths.py). None = nothing saved


class ToolBox:
    def __init__(self, tools_cfg: dict | None = None, announce: Callable[[str], None] | None = None,
                 knowledge: Any = None, memory: Any = None, data_dir: Path | str | None = None) -> None:
        tools_cfg = tools_cfg or {}
        self.enabled = bool(tools_cfg.get("enabled", True))
        raw_groups = tools_cfg.get("groups") or TOOL_MODULES
        if isinstance(raw_groups, str):     # "groups: timers, weather" instead of a list
            raw_groups = [g for g in raw_groups.replace(",", " ").split() if g]
        groups = {str(g).strip().lower() for g in raw_groups}
        unknown = sorted(g for g in groups if g not in TOOL_MODULES)
        if unknown:
            print(f"[tools] tools.groups has names I don't know: {', '.join(unknown)}. "
                  f"The groups are: {', '.join(TOOL_MODULES)}")
        # Notes tools appear only when notes are actually connected (and always when they are).
        if knowledge:
            groups.add("notes")
        else:
            groups.discard("notes")
        if memory is not None:
            groups.add("memory")
        else:
            groups.discard("memory")
        # Pulsar (his music player) only when tools.pulsar.enabled is on.
        if (tools_cfg.get("pulsar") or {}).get("enabled", False):
            groups.add("pulsar")
        else:
            groups.discard("pulsar")
        for mod in TOOL_MODULES:
            importlib.import_module(f"{__name__}.{mod}")
        hidden = memory.hidden_tools() if memory is not None else set()
        if getattr(knowledge, "watch", None) is None:
            hidden = set(hidden) | {"recent_docs"}     # only with a watch folder
        self.tools = ({n: t for n, t in _REGISTRY.items() if t.group in groups and n not in hidden}
                      if self.enabled else {})
        self.ctx = ToolContext(config=tools_cfg, knowledge=knowledge, memory=memory,
                               data_dir=Path(data_dir) if data_dir else None)
        self._alarms = "set_alarm" in self.tools
        if self._alarms:
            from . import alarms
            self.missed_alarms = alarms.attach(self.ctx)   # loads saved alarms (from before a restart)
        else:
            self.missed_alarms = []
        if announce is not None:
            self.set_announcer(announce)

    def set_announcer(self, announce: Callable[[str], None]) -> None:
        self.ctx.announce = announce
        if self._alarms:
            # Saved alarms start ringing only now, so one that comes due during boot is spoken, not just printed.
            from . import alarms
            alarms.start()

    def schemas(self) -> list[dict]:
        return [
            {"type": "function",
             "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in self.tools.values()
        ]

    def run(self, name: str, arguments: Any) -> str:
        t = self.tools.get(name)
        if t is None:
            return f"error: there is no tool called {name}"
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                arguments = {}
        arguments = {k: v for k, v in (arguments or {}).items() if k in t.parameters["properties"]}
        try:
            return str(t.func(self.ctx, **arguments))
        except Exception as e:  # never let a broken tool crash the conversation
            return f"error: {e}"
