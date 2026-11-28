"""Timers: "Stella, set a timer for ten minutes." She speaks up when it's done."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta

from . import tool

MAX_SECONDS = 24 * 3600


@dataclass
class _Timer:
    label: str
    seconds: float
    ends_at: float
    handle: threading.Timer


_timers: dict[int, _Timer] = {}
_lock = threading.Lock()
_next_id = 1


def speak_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    parts = []
    if h:
        parts.append(f"{h} hour" + ("s" if h != 1 else ""))
    if m:
        parts.append(f"{m} minute" + ("s" if m != 1 else ""))
    if s or not parts:
        parts.append(f"{s} second" + ("s" if s != 1 else ""))
    return " and ".join(parts) if len(parts) <= 2 else f"{parts[0]}, {parts[1]} and {parts[2]}"


def _name(t: _Timer) -> str:
    return f"{t.label} timer" if t.label else f"{speak_duration(t.seconds)} timer"


@tool(
    "set_timer",
    "Start a countdown timer. Stella announces out loud when it finishes. Give the length using "
    "any mix of hours, minutes and seconds.",
    {
        "hours": {"type": "number", "description": "Hours, can be 0"},
        "minutes": {"type": "number", "description": "Minutes, can be 0"},
        "seconds": {"type": "number", "description": "Seconds, can be 0"},
        "label": {"type": "string",
                  "description": "Only if he gave the timer a name, like pizza or laundry. Otherwise leave it "
                                 "empty. Never put the length here."},
    },
)
def set_timer(ctx, hours: float = 0, minutes: float = 0, seconds: float = 0, label: str = "") -> str:
    global _next_id
    total = float(hours or 0) * 3600 + float(minutes or 0) * 60 + float(seconds or 0)
    if total <= 0:
        return "error: the timer needs a length longer than zero"
    if total > MAX_SECONDS:
        return "error: timers can be at most 24 hours"
    label = (label or "").strip().lower().removesuffix(" timer")
    if re.search(r"\d|\b(hours?|minutes?|seconds?|mins?|secs?|hrs?)\b", label):
        label = ""  # the model put the length in the label ("30 seconds"); that's not a name

    with _lock:
        tid = _next_id
        _next_id += 1

    def fire():
        with _lock:
            t = _timers.pop(tid, None)
        if t is not None:
            ctx.announce(f"Your {_name(t)} is done.")

    handle = threading.Timer(total, fire)
    handle.daemon = True
    t = _Timer(label=label, seconds=total, ends_at=time.time() + total, handle=handle)
    with _lock:
        _timers[tid] = t
    handle.start()
    ends = (datetime.now() + timedelta(seconds=total)).strftime("%I:%M %p").lstrip("0")
    return f"Timer set: {speak_duration(total)}" + (f" ({label})" if label else "") + f". It ends at {ends}."


def active() -> list[dict]:
    """Running timers, soonest first (used by the web page's countdowns)."""
    with _lock:
        items = [(i, t) for i, t in _timers.items()]
    return sorted(({"id": i, "name": _name(t), "seconds": t.seconds, "ends_at": t.ends_at} for i, t in items),
                  key=lambda d: d["ends_at"])


@tool("list_timers", "List the timers that are currently running and how much time each has left.")
def list_timers(ctx) -> str:
    with _lock:
        running = list(_timers.values())
    if not running:
        return "No timers are running."
    now = time.time()
    lines = [f"{_name(t)}: {speak_duration(max(0, t.ends_at - now))} left" for t in running]
    return "Running timers: " + "; ".join(lines)


@tool(
    "cancel_timer",
    "Cancel a running timer by its label or length (like 'pizza' or '10 minute'), or 'all' to cancel every timer.",
    {"which": {"type": "string", "description": "Label or length of the timer, or 'all'"}},
    required=["which"],
)
def cancel_timer(ctx, which: str = "all") -> str:
    which = (which or "all").strip().lower()
    with _lock:
        if which in ("all", "everything", "every timer", "all timers"):
            hits = list(_timers.items())
        else:
            hits = [(i, t) for i, t in _timers.items() if which in _name(t)]
            if not hits and len(_timers) == 1:  # "cancel the timer" with only one running
                hits = list(_timers.items())
        for i, t in hits:
            t.handle.cancel()
            del _timers[i]
    if not hits:
        return f"error: no running timer matches '{which}'"
    return "Cancelled: " + ", ".join(_name(t) for _, t in hits)


@tool("get_time", "Get the current time (and today's date). Use whenever he asks what time or what day it is. "
                  "If he asked the time, answer with just the time; only mention the date if he asked for it.")
def get_time(ctx) -> str:
    now = datetime.now()
    clock = now.strftime("%I:%M %p").lstrip("0")
    date = now.strftime("%A, %B %d, %Y").replace(" 0", " ")
    # Laid out so the model says the time on its own, and only reads the date out when asked.
    return f"Time: {clock}. (Date, only if he asked for the day or date: {date}.)"
