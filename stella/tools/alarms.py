"""Alarms: "Stella, wake me at 7:30." / "Set an alarm for 6 pm tomorrow."

Unlike a timer (a countdown), an alarm is a clock time. She speaks up when it comes, the same way
she does for a timer.

- The LLM passes the time and the day as words ("7:30 am", "tomorrow"); the date math happens here
  in code, because small models are bad at working out what day "next Friday" is.
- Alarms are saved to alarms.json in her data folder (never in git), so they survive a restart. One that came due
  while she was off is dropped, and the boot log says so.
- One background thread checks the wall clock every few seconds instead of sleeping for hours, so an
  alarm still goes off on time after the laptop sleeps, or the clocks change for daylight saving.
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from . import tool

FILE_NAME = "alarms.json"
TICK = 5.0                         # seconds between clock checks when nothing is due sooner
MAX_AHEAD = timedelta(days=366)
MAX_ALARMS = 20
LATE = timedelta(minutes=10)       # rang this late (the PC was asleep): she says she missed it instead

_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


@dataclass
class _Alarm:
    id: int
    when: datetime          # local wall-clock time, no timezone
    label: str = ""


_alarms: dict[int, _Alarm] = {}
_lock = threading.Lock()
_save_lock = threading.Lock()   # one write to alarms.json at a time (the tools and the clock thread both save)
_next_id = 1
_path: Path | None = None   # alarms.json in her data folder, or None (tests, or no data folder): nothing saved
_ctx: Any = None            # the ToolContext whose announce() speaks the alarm
_wake = threading.Event()   # set when the list changes, so the clock thread re-checks right away
_thread: threading.Thread | None = None


# ---------------------------------------------------------------------------- understanding the time

def _clock(dt: datetime) -> str:
    return dt.strftime("%I:%M %p").lstrip("0").replace(":00 ", " ")


def _day_words(dt: datetime, now: datetime) -> str:
    days = (dt.date() - now.date()).days
    if days == 0:
        return "tonight" if dt.hour >= 18 else "today"
    if days == 1:
        return "tomorrow"
    if days < 7:
        return dt.strftime("%A")
    return dt.strftime("%A, %B %d").replace(" 0", " ")


def spoken(dt: datetime, now: datetime | None = None) -> str:
    """'7:30 AM tomorrow', '6 PM Friday', '9 AM Monday, January 5'."""
    return f"{_clock(dt)} {_day_words(dt, now or datetime.now())}"


def _next_weekday(today: date, wd: int) -> date:
    ahead = (wd - today.weekday()) % 7
    return today + timedelta(days=ahead or 7)    # "Friday" said on a Friday means next week


def _take_date(text: str, now: datetime) -> tuple[date | None, bool, str]:
    """Finds the day in the text. Returns (that date or None, whether he said 'today', what's left of the text)."""
    today = now.date()
    m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text)
    if m:
        return date(int(m[1]), int(m[2]), int(m[3])), False, text.replace(m[0], " ")
    mon = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
    m = (re.search(rf"\b{mon}\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", text)
         or re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{mon}", text))
    if m:
        a, b = m.groups()
        month_word, day_num = (a, b) if not a.isdigit() else (b, a)
        d = date(today.year, _MONTHS.index(month_word[:3]) + 1, int(day_num))
        if d < today:
            d = d.replace(year=today.year + 1)
        return d, False, text.replace(m[0], " ")
    if re.search(r"\bday after tomorrow\b", text):
        return today + timedelta(days=2), False, text.replace("day after tomorrow", " ")
    if re.search(r"\btomorrow\b", text):
        return today + timedelta(days=1), False, text.replace("tomorrow", " ")
    if re.search(r"\b(today|tonight)\b", text) or re.search(r"\bthis (morning|afternoon|evening)\b", text):
        return today, True, re.sub(r"\b(today|tonight|this)\b", " ", text)
    for i, name in enumerate(_DAYS):
        m = re.search(rf"\b{name[:3]}(?:{name[3:]})?s?\b", text)
        if m:
            return _next_weekday(today, i), False, text.replace(m[0], " ")
    return None, False, text


def parse_when(time_text: str, day_text: str = "", now: datetime | None = None) -> datetime:
    """Turns '7:30', '6 pm', '18:00', 'noon' (plus a day like 'tomorrow', 'friday', 'dec 20')
    into the next matching local time. Raises ValueError with a reason she can say."""
    now = now or datetime.now()
    text = f" {time_text or ''} {day_text or ''} ".lower()
    text = re.sub(r"\b([ap])\.\s?m\.?", r"\1m", text).replace("o'clock", " ").replace("oclock", " ")
    if re.search(r"\bin\s+(an?|\d+(\.\d+)?)\s*(hours?|hrs?|minutes?|mins?|seconds?|secs?)\b", text):
        raise ValueError("that's a countdown, not a clock time: use set_timer for it")

    day, said_today, rest = _take_date(text, now)

    half = None                                     # am / pm, if he said it or the day part implies it
    if re.search(r"\bmorning\b", rest):
        half = "am"
    elif re.search(r"\b(afternoon|evening|tonight|night)\b", text):
        half = "pm"

    if re.search(r"\bnoon\b|\bmidday\b", rest):
        hour, minute, half = 12, 0, "pm"
    elif re.search(r"\bmidnight\b", rest):
        hour, minute, half = 0, 0, None
        if day is None:
            day = now.date() + timedelta(days=1)    # "midnight" means the one coming up tonight
    else:
        m = (re.search(r"\b(\d{1,2})\s*[:.]\s*(\d{2})\s*(am|pm|a|p)?\b", rest)
             or re.search(r"\b(\d{1,2})()\s*(am|pm|a|p)\b", rest)
             or re.search(r"\b(\d{3,4})()\s*(am|pm|a|p)?\b", rest)
             or re.search(r"\b(\d{1,2})()()\b", rest))
        if not m:
            raise ValueError("I need a clock time for the alarm, like 7:30 am")
        num, mins, ap = m.groups()
        if len(num) >= 3 and not mins:               # "730" or "0730" (how speech-to-text sometimes writes it)
            num, mins = num[:-2], num[-2:]
        hour, minute = int(num), int(mins or 0)
        if ap:
            half = "am" if ap.startswith("a") else "pm"
        if hour > 23 or minute > 59 or (half and not 1 <= hour <= 12):
            raise ValueError(f"'{time_text}' isn't a real clock time")

    if half == "am":
        hours = [hour % 12]
    elif half == "pm":
        hours = [hour % 12 + 12]
    elif 1 <= hour <= 12:
        hours = [hour % 12, hour % 12 + 12]          # no am or pm: whichever comes first
    else:
        hours = [hour]                               # 0:30, 13:00 to 23:59: already a 24-hour time

    if day is not None:
        options = [datetime.combine(day, datetime.min.time()).replace(hour=h, minute=minute) for h in hours]
        if not said_today and len(options) == 2:
            options = options[:1]                    # "tomorrow at 6": an alarm, so 6 in the morning
        future = [o for o in options if o > now]
        if not future:
            raise ValueError(f"{_clock(options[-1])} already passed today")
        when = min(future)
    else:
        options = [now.replace(hour=h, minute=minute, second=0, microsecond=0) + timedelta(days=d)
                   for d in (0, 1) for h in hours]
        when = min(o for o in options if o > now)
    if when - now > MAX_AHEAD:
        raise ValueError("alarms can be at most a year ahead")
    return when


# ---------------------------------------------------------------------------- saving and the clock thread

def _save() -> None:
    if _path is None:
        return
    with _lock:
        items = [{"when": a.when.isoformat(timespec="seconds"), "label": a.label}
                 for a in sorted(_alarms.values(), key=lambda a: a.when)]
    try:
        with _save_lock:
            _path.parent.mkdir(parents=True, exist_ok=True)
            tmp = _path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"alarms": items}, indent=2), encoding="utf-8")
            os.replace(tmp, _path)    # all or nothing: a crash mid-write never leaves half a file
    except OSError as e:
        print(f"[alarms] couldn't save {_path}: {e}")


def _add(when: datetime, label: str) -> _Alarm:
    global _next_id
    with _lock:
        a = _Alarm(id=_next_id, when=when, label=label)
        _next_id += 1
        _alarms[a.id] = a
    _wake.set()
    return a


def attach(ctx) -> list[str]:
    """Called when the toolbox is made. With a data folder, loads the saved alarms. Returns the
    ones that came due while she was off (dropped, so the boot log can mention them)."""
    global _path, _ctx
    _ctx = ctx
    _path = Path(ctx.data_dir) / FILE_NAME if getattr(ctx, "data_dir", None) else None
    if _path is None:
        return []
    try:
        saved = json.loads(_path.read_text(encoding="utf-8")).get("alarms", []) if _path.exists() else []
    except (OSError, ValueError, AttributeError) as e:
        print(f"[alarms] couldn't read {_path} ({e}); starting with no alarms")
        saved = []
    with _lock:
        _alarms.clear()
    now, missed = datetime.now(), []
    for item in saved:
        try:
            when = datetime.fromisoformat(str(item["when"]))
        except (KeyError, TypeError, ValueError):
            continue
        label = str(item.get("label") or "")
        if when <= now:
            missed.append(f"{_clock(when)} {when.strftime('%a')}" + (f" ({label})" if label else ""))
        else:
            _add(when, label)
    if missed:
        _save()
    return missed


def start() -> None:
    """Starts the clock thread (once). Alarms only ring after this."""
    global _thread
    with _lock:
        if _thread is not None and _thread.is_alive():
            return
        _thread = threading.Thread(target=_run, name="stella-alarms", daemon=True)
        _thread.start()


def _ring(a: _Alarm, now: datetime | None = None) -> str:
    if (now or datetime.now()) - a.when > LATE:   # the laptop slept through it
        name = f"{a.label} alarm" if a.label else "alarm"
        return f"Heads up, your {_clock(a.when)} {name} went off while your PC was asleep."
    if a.label:
        return f"It's {_clock(a.when)}. Your {a.label} alarm is going off."
    return f"It's {_clock(a.when)}. That's your alarm."


def _run() -> None:
    while True:
        _wake.clear()
        now = datetime.now()
        with _lock:
            due = [a for a in _alarms.values() if a.when <= now]
            for a in due:
                del _alarms[a.id]
            upcoming = min((a.when for a in _alarms.values()), default=None)
        if due:
            _save()
            for a in sorted(due, key=lambda a: a.when):
                try:
                    _ctx.announce(_ring(a, now))
                except Exception as e:   # a broken speaker must not kill the alarm clock
                    print(f"[alarms] {e}")
        wait = TICK
        if upcoming is not None:
            wait = min(TICK, max(0.01, (upcoming - datetime.now()).total_seconds()))
        _wake.wait(wait)


def active() -> list[dict]:
    """Upcoming alarms, soonest first (for the web page, next to the timers)."""
    with _lock:
        items = list(_alarms.values())
    return [{"id": f"alarm-{a.id}", "kind": "alarm", "name": f"{a.label} alarm" if a.label else "alarm",
             "ends_at": a.when.timestamp()} for a in sorted(items, key=lambda a: a.when)]


def _reset() -> None:
    """Forget every alarm in memory (tests use this to fake a restart)."""
    with _lock:
        _alarms.clear()


# ---------------------------------------------------------------------------- the tools

def _clean_label(label: str) -> str:
    label = re.sub(r"\s+", " ", (label or "").strip().lower()).removesuffix(" alarm").strip()
    if re.search(r"\d|\b(am|pm|tomorrow|today|tonight|morning|alarm)\b", label) or label in _DAYS:
        return ""   # the model put the time or day in the label; that's not a name
    return label[:40]


@tool(
    "set_alarm",
    "Set an alarm for a clock time ('wake me at 7:30', 'alarm for 6 pm tomorrow'). Stella says it out loud "
    "when the time comes. For 'in 20 minutes' use set_timer instead. Put am or pm in the time when he said it "
    "or it's obvious (waking up is usually am); otherwise the next time it comes around is used.",
    {
        "time": {"type": "string", "description": "The clock time as he said it, like '7:30 am', '6 pm', '18:00' or 'noon'"},
        "day": {"type": "string",
                "description": "Only if he said a day: 'today', 'tomorrow', a weekday like 'friday', or a date "
                               "like 'december 20'. Leave empty otherwise."},
        "label": {"type": "string",
                  "description": "Only if he gave it a name, like gym or meds. Otherwise leave it empty. "
                                 "Never put the time here."},
    },
    required=["time"],
    group="timers",
)
def set_alarm(ctx, time: str = "", day: str = "", label: str = "") -> str:
    global _ctx
    try:
        when = parse_when(str(time or ""), str(day or ""))
    except ValueError as e:
        return f"error: {e}"
    with _lock:
        if len(_alarms) >= MAX_ALARMS:
            return f"error: there are already {MAX_ALARMS} alarms set; cancel one first"
        clash = any(a.when == when for a in _alarms.values())
    if clash:
        return f"There's already an alarm at {spoken(when)}."
    _ctx = ctx
    label = _clean_label(str(label or ""))
    _add(when, label)
    _save()
    start()
    return f"Alarm set for {spoken(when)}" + (f" ({label})" if label else "") + "."


@tool("list_alarms", "List the alarms that are set and when each goes off.", group="timers")
def list_alarms(ctx) -> str:
    with _lock:
        items = sorted(_alarms.values(), key=lambda a: a.when)
    if not items:
        return "No alarms are set."
    now = datetime.now()
    return "Alarms: " + "; ".join(spoken(a.when, now) + (f" ({a.label})" if a.label else "") for a in items)


def _matches(a: _Alarm, which: str, now: datetime) -> bool:
    words = f"{a.label} alarm {spoken(a.when, now)} {a.when.strftime('%A %H:%M')} {_clock(a.when)}".lower()
    if which in words or which.replace(" ", "") in words.replace(" ", ""):
        return True
    m = re.search(r"\b(\d{1,2})(?:\s*[:.]\s*(\d{2}))?\s*(am|pm)?\b", which)
    if m:                                  # "the 7 30 one", "seven thirty": compare the clock time itself
        h, mi, ap = int(m[1]), int(m[2] or 0), m[3]
        hours = {h % 12 + (12 if ap == "pm" else 0)} if ap else {h % 12, h % 12 + 12, h}
        return a.when.hour in hours and a.when.minute == mi
    return False


@tool(
    "cancel_alarm",
    "Cancel an alarm by its label or time (like 'gym' or '7:30'), or 'all' to cancel every alarm.",
    {"which": {"type": "string", "description": "Label or time of the alarm, or 'all'"}},
    required=["which"],
    group="timers",
)
def cancel_alarm(ctx, which: str = "") -> str:
    which = re.sub(r"\b(the|my|one|alarm|alarms|for|at)\b", " ", (which or "").strip().lower())
    which = re.sub(r"\s+", " ", which).strip()
    now = datetime.now()
    with _lock:
        if which in ("all", "everything", "every", "all of them", "all my", "every single"):
            hits = list(_alarms.values())
        else:
            hits = [a for a in _alarms.values() if which and _matches(a, which, now)]
            vague = not re.search(r"\d|noon|midnight|" + "|".join(d[:3] for d in _DAYS), which)
            if not hits and vague and len(_alarms) == 1:   # "cancel my alarm" with only one set
                hits = list(_alarms.values())
        for a in hits:
            del _alarms[a.id]
    if not hits:
        if not which and _alarms:
            return "error: there's more than one alarm set. Ask him which one (or 'all')"
        return f"error: no alarm matches '{which}'" if which else "error: no alarms are set"
    _save()
    _wake.set()
    return "Cancelled: " + ", ".join(f"{spoken(a.when, now)} alarm" + (f" ({a.label})" if a.label else "")
                                     for a in sorted(hits, key=lambda a: a.when))
