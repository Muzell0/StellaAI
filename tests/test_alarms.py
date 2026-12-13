"""Alarms: understanding clock times, set/list/cancel, ringing, and surviving a restart.
Plain Python only: no Ollama, no audio, no extra packages."""

import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.tools import ToolBox, ToolContext  # noqa: E402
from stella.tools import alarms  # noqa: E402

SUN_NIGHT = datetime(2026, 12, 13, 23, 5)      # a Sunday, 11:05 PM
SUN_AFTERNOON = datetime(2026, 12, 13, 14, 0)  # same Sunday, 2 PM


@pytest.fixture(autouse=True)
def clean_alarms(monkeypatch):
    """Every test starts and ends with no alarms and nothing saved to the real data folder."""
    monkeypatch.setattr(alarms, "TICK", 0.05)
    alarms._reset()
    alarms._path = None
    yield
    alarms._reset()
    alarms._path = None


def when(time_text, day="", now=SUN_NIGHT):
    return alarms.parse_when(time_text, day, now)


# ---------- understanding the time ----------

def test_times_with_and_without_am_pm():
    assert when("7:30 am") == datetime(2026, 12, 14, 7, 30)        # already past today: tomorrow
    assert when("7:30") == datetime(2026, 12, 14, 7, 30)           # no am/pm at 11 PM: the morning one
    assert when("5", now=SUN_AFTERNOON) == datetime(2026, 12, 13, 17, 0)   # at 2 PM, "5" means 5 PM today
    assert when("6 pm", now=SUN_AFTERNOON) == datetime(2026, 12, 13, 18, 0)
    assert when("18:00", now=SUN_AFTERNOON) == datetime(2026, 12, 13, 18, 0)
    assert when("7.30 p.m.") == datetime(2026, 12, 14, 19, 30)
    assert when("730") == datetime(2026, 12, 14, 7, 30)            # how speech-to-text sometimes writes it
    assert when("7 o'clock in the morning") == datetime(2026, 12, 14, 7, 0)
    assert when("noon", now=SUN_AFTERNOON) == datetime(2026, 12, 14, 12, 0)
    assert when("midnight") == datetime(2026, 12, 14, 0, 0)
    assert when("12 am", now=SUN_AFTERNOON) == datetime(2026, 12, 14, 0, 0)


def test_days():
    assert when("6 pm", "tomorrow") == datetime(2026, 12, 14, 18, 0)
    assert when("6", "tomorrow") == datetime(2026, 12, 14, 6, 0)          # an alarm with a day: the morning
    assert when("6 am tomorrow") == datetime(2026, 12, 14, 6, 0)          # day inside the time is fine too
    assert when("7", "friday") == datetime(2026, 12, 18, 7, 0)
    assert when("7 am", "sunday") == datetime(2026, 12, 20, 7, 0)          # "Sunday" on a Sunday: next week
    assert when("9", "tonight", now=SUN_AFTERNOON) == datetime(2026, 12, 13, 21, 0)
    assert when("9", "today", now=SUN_AFTERNOON) == datetime(2026, 12, 13, 21, 0)
    assert when("8", "day after tomorrow") == datetime(2026, 12, 15, 8, 0)
    assert when("8 am", "december 20") == datetime(2026, 12, 20, 8, 0)
    assert when("8 am", "20th of december") == datetime(2026, 12, 20, 8, 0)
    assert when("8 am", "march 3") == datetime(2027, 3, 3, 8, 0)           # already gone this year: next year
    assert when("8 am", "2027-01-05") == datetime(2027, 1, 5, 8, 0)


@pytest.mark.parametrize("time_text, day, why", [
    ("in 20 minutes", "", "set_timer"),
    ("banana", "", "clock time"),
    ("25:00", "", "real clock time"),
    ("13 pm", "", "real clock time"),
    ("1 pm", "today", "already passed"),
])
def test_bad_times_explain_themselves(time_text, day, why):
    with pytest.raises(ValueError, match=why):
        alarms.parse_when(time_text, day, SUN_AFTERNOON)


def test_spoken_times():
    assert alarms.spoken(datetime(2026, 12, 14, 7, 30), SUN_NIGHT) == "7:30 AM tomorrow"
    assert alarms.spoken(datetime(2026, 12, 13, 21, 0), SUN_AFTERNOON) == "9 PM tonight"
    assert alarms.spoken(datetime(2026, 12, 18, 18, 0), SUN_NIGHT) == "6 PM Friday"
    assert alarms.spoken(datetime(2027, 1, 5, 8, 0), SUN_NIGHT) == "8 AM Tuesday, January 5"


# ---------- the tools ----------

def test_alarms_are_part_of_the_timers_group():
    assert {"set_alarm", "list_alarms", "cancel_alarm"} <= set(ToolBox({"groups": ["timers"]}).tools)
    assert "set_alarm" not in ToolBox({"groups": ["apps"]}).tools


def test_set_list_and_cancel():
    box = ToolBox({"groups": ["timers"]}, announce=lambda t: None)
    out = box.run("set_alarm", {"time": "7:30 am", "day": "tomorrow", "label": "Gym alarm"})
    assert out.startswith("Alarm set for 7:30 AM tomorrow (gym)")
    assert box.run("set_alarm", {"time": "7:30 am", "day": "tomorrow"}).startswith("There's already an alarm")
    assert box.run("set_alarm", {"time": "6 pm", "day": "tomorrow", "label": "6 pm"}) == "Alarm set for 6 PM tomorrow."
    listed = box.run("list_alarms", {})
    assert listed == "Alarms: 7:30 AM tomorrow (gym); 6 PM tomorrow"
    assert "gym" in box.run("cancel_alarm", {"which": "the gym alarm"})
    assert box.run("cancel_alarm", {"which": "8:15"}).startswith("error")
    assert "6 PM" in box.run("cancel_alarm", {"which": "my alarm"})        # only one left: that one
    assert box.run("list_alarms", {}) == "No alarms are set."


def test_cancel_by_time_and_all():
    box = ToolBox({"groups": ["timers"]}, announce=lambda t: None)
    box.run("set_alarm", {"time": "6:45 am", "day": "tomorrow"})
    box.run("set_alarm", {"time": "9 pm", "day": "friday"})
    box.run("set_alarm", {"time": "10 am", "day": "saturday"})
    assert "more than one" in box.run("cancel_alarm", {"which": "my alarm"})   # which one? never all of them
    assert "6:45 AM" in box.run("cancel_alarm", {"which": "6:45"})
    assert "9 PM" in box.run("cancel_alarm", {"which": "friday"})
    assert box.run("cancel_alarm", {"which": "all"}).startswith("Cancelled")
    assert alarms.active() == []


def test_bad_input_is_an_error_not_a_crash():
    box = ToolBox({"groups": ["timers"]})
    assert box.run("set_alarm", {"time": "in ten minutes"}).startswith("error")
    assert box.run("set_alarm", {}).startswith("error")
    assert box.run("set_alarm", '{"time": "lunch"}').startswith("error")


def test_web_page_sees_alarms():
    box = ToolBox({"groups": ["timers"]})
    box.run("set_alarm", {"time": "7 am", "day": "tomorrow", "label": "meds"})
    [a] = alarms.active()
    assert a["kind"] == "alarm" and a["name"] == "meds alarm"
    assert datetime.fromtimestamp(a["ends_at"]).strftime("%H:%M") == "07:00"


# ---------- ringing ----------

def test_alarm_rings_out_loud_then_goes_away(tmp_path):
    heard = []
    ctx = ToolContext(announce=heard.append, data_dir=tmp_path)
    alarms.attach(ctx)
    soon = datetime.now() + timedelta(seconds=0.3)
    alarms._add(soon, "gym")
    alarms._save()
    alarms.start()
    for _ in range(60):
        if heard:
            break
        time.sleep(0.05)
    assert heard == [f"It's {alarms._clock(soon)}. Your gym alarm is going off."]
    assert alarms.active() == []
    assert json.loads((tmp_path / "alarms.json").read_text(encoding="utf-8")) == {"alarms": []}   # gone from disk too


def test_an_alarm_the_laptop_slept_through_says_so():
    a = alarms._Alarm(id=99, when=datetime(2026, 12, 14, 7, 30), label="gym")
    assert alarms._ring(a, datetime(2026, 12, 14, 7, 30, 1)) == "It's 7:30 AM. Your gym alarm is going off."
    assert "went off while your PC was asleep" in alarms._ring(a, datetime(2026, 12, 14, 9, 0))


# ---------- surviving a restart ----------

def test_alarms_survive_a_restart(tmp_path):
    box = ToolBox({"groups": ["timers"]}, data_dir=tmp_path)
    box.run("set_alarm", {"time": "7:30 am", "day": "tomorrow", "label": "gym"})
    saved = json.loads((tmp_path / "alarms.json").read_text(encoding="utf-8"))
    assert saved["alarms"][0]["label"] == "gym" and saved["alarms"][0]["when"].endswith("T07:30:00")

    alarms._reset()                                           # Stella closes...
    assert ToolBox({"groups": ["timers"]}).run("list_alarms", {}) == "No alarms are set."
    again = ToolBox({"groups": ["timers"]}, data_dir=tmp_path)   # ...and boots again
    assert again.missed_alarms == []
    assert again.run("list_alarms", {}) == "Alarms: 7:30 AM tomorrow (gym)"
    again.run("cancel_alarm", {"which": "gym"})
    assert json.loads((tmp_path / "alarms.json").read_text(encoding="utf-8")) == {"alarms": []}


def test_alarms_missed_while_off_are_reported_and_dropped(tmp_path):
    past = (datetime.now() - timedelta(hours=2)).replace(second=0, microsecond=0)
    future = (datetime.now() + timedelta(days=1)).replace(second=0, microsecond=0)
    (tmp_path / "alarms.json").write_text(json.dumps({"alarms": [
        {"when": past.isoformat(), "label": "meds"}, {"when": future.isoformat(), "label": ""},
        {"when": "not a time"}]}), encoding="utf-8")
    box = ToolBox({"groups": ["timers"]}, data_dir=tmp_path)
    assert len(box.missed_alarms) == 1 and "(meds)" in box.missed_alarms[0]
    assert len(alarms.active()) == 1
    saved = json.loads((tmp_path / "alarms.json").read_text(encoding="utf-8"))["alarms"]
    assert [a["when"] for a in saved] == [future.isoformat(timespec="seconds")]


def test_a_broken_alarm_file_doesnt_stop_her_booting(tmp_path, capsys):
    (tmp_path / "alarms.json").write_text("{ this is not json", encoding="utf-8")
    box = ToolBox({"groups": ["timers"]}, data_dir=tmp_path)
    assert box.run("list_alarms", {}) == "No alarms are set."
    assert "couldn't read" in capsys.readouterr().out
