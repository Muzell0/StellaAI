"""Weather: "Stella, what's the weather?" / "will it rain tomorrow in Philly?"

Uses Open-Meteo (open-meteo.com), which is free and needs no API key or account:
- the geocoding API turns a city name into a latitude and longitude
- the forecast API gives the current conditions and a daily forecast for that spot

Only the place name (or your configured coordinates) is sent, nothing else. Settings live under
tools.weather in config.yaml; put your own city in config.local.yaml so it never gets pushed.
Remove `weather` from tools.groups to turn it off.
"""

from __future__ import annotations

import re
import threading
from datetime import date
from typing import Optional

from . import tool

DEFAULTS = {
    "location": "",              # home city ("Chicago" or "Springfield, IL") or "lat, lon". Empty = ask him
    "units": "fahrenheit",       # fahrenheit (wind in mph) or celsius (wind in km/h)
    "days": 7,                   # how many days of forecast to fetch (1 to 16)
    "timeout_seconds": 8,        # longest she waits for the weather service
    "geocode_url": "https://geocoding-api.open-meteo.com/v1/search",
    "forecast_url": "https://api.open-meteo.com/v1/forecast",
}

# WMO weather codes (what Open-Meteo reports) in plain words.
WMO_CODES = {
    0: "clear sky",
    1: "mostly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "freezing fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    56: "light freezing drizzle",
    57: "freezing drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "freezing rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    77: "snow grains",
    80: "light rain showers",
    81: "rain showers",
    82: "violent rain showers",
    85: "light snow showers",
    86: "heavy snow showers",
    95: "thunderstorms",
    96: "thunderstorms with light hail",
    99: "thunderstorms with heavy hail",
}

# Short names people say that the geocoder doesn't know.
NICKNAMES = {
    "philly": "Philadelphia, Pennsylvania",
    "nyc": "New York, New York",
    "new york city": "New York, New York",
    "la": "Los Angeles, California",
    "sf": "San Francisco, California",
    "dc": "Washington, District of Columbia",
    "washington dc": "Washington, District of Columbia",
    "washington d.c.": "Washington, District of Columbia",
}

US_STATES = {
    "al": "alabama", "ak": "alaska", "az": "arizona", "ar": "arkansas", "ca": "california",
    "co": "colorado", "ct": "connecticut", "de": "delaware", "dc": "district of columbia",
    "fl": "florida", "ga": "georgia", "hi": "hawaii", "id": "idaho", "il": "illinois",
    "in": "indiana", "ia": "iowa", "ks": "kansas", "ky": "kentucky", "la": "louisiana",
    "me": "maine", "md": "maryland", "ma": "massachusetts", "mi": "michigan", "mn": "minnesota",
    "ms": "mississippi", "mo": "missouri", "mt": "montana", "ne": "nebraska", "nv": "nevada",
    "nh": "new hampshire", "nj": "new jersey", "nm": "new mexico", "ny": "new york",
    "nc": "north carolina", "nd": "north dakota", "oh": "ohio", "ok": "oklahoma", "or": "oregon",
    "pa": "pennsylvania", "ri": "rhode island", "sc": "south carolina", "sd": "south dakota",
    "tn": "tennessee", "tx": "texas", "ut": "utah", "vt": "vermont", "va": "virginia",
    "wa": "washington", "wv": "west virginia", "wi": "wisconsin", "wy": "wyoming",
}

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

_LATLON = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*$")

# Geocoding results, kept while Stella runs: (geocode_url, place) -> (name, lat, lon)
_geo_cache: dict[tuple[str, str], tuple[str, float, float]] = {}
_geo_lock = threading.Lock()


class WeatherError(Exception):
    """Something she can say out loud: a place not found, a time-out, the service being down."""


def settings(ctx) -> dict:
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in ((ctx.config or {}).get("weather") or {}).items() if v is not None})
    return cfg


def _celsius(cfg: dict) -> bool:
    return str(cfg.get("units") or "").strip().lower().startswith("c")


def describe(code) -> str:
    try:
        return WMO_CODES.get(int(code), "unknown conditions")
    except (TypeError, ValueError):
        return "unknown conditions"


# ---------- talking to Open-Meteo ----------

def _get(url: str, params: dict, cfg: dict) -> dict:
    import httpx
    timeout = float(cfg["timeout_seconds"])
    try:
        r = httpx.get(url, params=params, timeout=timeout)
    except httpx.TimeoutException:
        raise WeatherError(f"the weather service took longer than {timeout:g} seconds, so I gave up")
    except httpx.HTTPError:
        raise WeatherError("I couldn't reach the weather service (no internet, or it's down)")
    if r.status_code >= 400:
        raise WeatherError(f"the weather service isn't answering right now (HTTP {r.status_code})")
    try:
        return r.json()
    except ValueError:
        raise WeatherError("the weather service sent back something I couldn't read")


def _matches(result: dict, qualifier: str) -> bool:
    q = qualifier.strip().lower().rstrip(".")
    if not q:
        return True
    q = US_STATES.get(q, q)
    fields = [result.get("admin1"), result.get("admin2"), result.get("country"), result.get("country_code")]
    fields = [str(f).lower() for f in fields if f]
    if q in ("usa", "us", "united states of america", "america"):
        q = "united states"
    if q in ("uk", "england", "britain", "great britain"):
        return "gb" in fields or "united kingdom" in fields
    return any(q == f or q in f for f in fields)


def _label(result: dict) -> str:
    parts = [result.get("name"), result.get("admin1"), result.get("country")]
    out: list[str] = []
    for p in parts:
        if p and p not in out:
            out.append(str(p))
    return ", ".join(out)


def geocode(place: str, cfg: dict) -> tuple[str, float, float]:
    """(display name, latitude, longitude) for a place he said. 'lat, lon' is used as is."""
    place = re.sub(r"\s+", " ", (place or "").strip().strip("\"'.?!"))
    m = _LATLON.match(place)
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
        return f"{lat:g}, {lon:g}", lat, lon
    place = NICKNAMES.get(place.lower(), place)
    key = (str(cfg["geocode_url"]), place.lower())
    with _geo_lock:
        if key in _geo_cache:
            return _geo_cache[key]
    # Open-Meteo searches by place name only, so "Springfield, IL" is looked up as "Springfield"
    # and the ", PA" part picks the right one out of the matches.
    name, _, qualifier = place.partition(",")
    name = name.strip()
    if not name:
        raise WeatherError("no place given")
    params = {"name": name, "count": 10 if qualifier.strip() else 1, "language": "en", "format": "json"}
    data = _get(str(cfg["geocode_url"]), params, cfg)
    results = [r for r in (data.get("results") or [])
               if r.get("latitude") is not None and r.get("longitude") is not None]
    if qualifier.strip():
        picked = [r for r in results if _matches(r, qualifier.split(",")[0])]
        results = picked or results
    if not results:
        raise WeatherError(f"I couldn't find a place called {place!r}")
    best = results[0]
    found = (_label(best), float(best["latitude"]), float(best["longitude"]))
    with _geo_lock:
        _geo_cache[key] = found
    return found


def forecast(lat: float, lon: float, cfg: dict) -> dict:
    celsius = _celsius(cfg)
    try:
        days = max(1, min(16, int(cfg.get("days") or 7)))
    except (TypeError, ValueError):
        days = 7
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        "temperature_unit": "celsius" if celsius else "fahrenheit",
        "wind_speed_unit": "kmh" if celsius else "mph",
        "timezone": "auto",
        "forecast_days": days,
    }
    return _get(str(cfg["forecast_url"]), params, cfg)


# ---------- turning the numbers into words ----------

def _num(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _deg(value, celsius: bool) -> str:
    v = _num(value)
    return "?" if v is None else f"{round(v):d}°{'C' if celsius else 'F'}"


def _days(data: dict) -> list[dict]:
    daily = data.get("daily") or {}
    times = daily.get("time") or []
    out = []
    for i, t in enumerate(times):
        try:
            d = date.fromisoformat(str(t))
        except ValueError:
            continue
        def pick(key):
            values = daily.get(key) or []
            return values[i] if i < len(values) else None
        out.append({"date": d, "code": pick("weather_code"), "high": pick("temperature_2m_max"),
                    "low": pick("temperature_2m_min"), "rain": pick("precipitation_probability_max")})
    return out


def _day_line(day: dict, label: str, celsius: bool) -> str:
    line = (f"{label}: {describe(day['code'])}, high {_deg(day['high'], celsius)}, "
            f"low {_deg(day['low'], celsius)}")
    rain = _num(day["rain"])
    if rain is not None:
        line += f", {round(rain):d}% chance of rain"
    return line


def _day_label(day: dict, index: int) -> str:
    weekday = WEEKDAYS[day["date"].weekday()].capitalize()
    if index == 0:
        return f"Today ({weekday})"
    if index == 1:
        return f"Tomorrow ({weekday})"
    return f"{weekday} {day['date'].strftime('%b')} {day['date'].day}"


def _current_line(data: dict, celsius: bool) -> str:
    cur = data.get("current") or {}
    if not cur:
        return ""
    line = f"Right now: {_deg(cur.get('temperature_2m'), celsius)}"
    feels = _num(cur.get("apparent_temperature"))
    if feels is not None and round(feels) != round(_num(cur.get("temperature_2m")) or feels):
        line += f" (feels like {_deg(feels, celsius)})"
    line += f", {describe(cur.get('weather_code'))}"
    wind = _num(cur.get("wind_speed_10m"))
    if wind is not None:
        line += f", wind {round(wind):d} {'km/h' if celsius else 'mph'}"
    hum = _num(cur.get("relative_humidity_2m"))
    if hum is not None:
        line += f", humidity {round(hum):d}%"
    return line


def _pick_days(day: str, days: list[dict]) -> list[int]:
    """Which forecast days he asked about, as indexes into days. Raises WeatherError for a day
    the forecast doesn't cover or words it doesn't understand."""
    d = re.sub(r"[^a-z0-9 -]", "", (day or "").strip().lower())
    d = re.sub(r"^(this|next|on|for) ", "", d).strip()
    if d in ("week", "the week", "whole week", "7 days", "seven days", "next few days", "few days",
             "next 7 days", "forecast", "next week"):
        return list(range(len(days)))
    if d in ("weekend", "the weekend"):
        picked = [i for i, x in enumerate(days) if x["date"].weekday() >= 5]
        if not picked:
            raise WeatherError("the forecast doesn't reach the weekend yet")
        return picked[:2]
    if d in ("tomorrow", "tmrw", "tomorrow night", "tomorrow morning"):
        if len(days) < 2:
            raise WeatherError("the forecast doesn't reach tomorrow")
        return [1]
    if d in WEEKDAYS or d.rstrip("s") in WEEKDAYS:
        wanted = WEEKDAYS.index(d if d in WEEKDAYS else d.rstrip("s"))
        for i, x in enumerate(days):
            if x["date"].weekday() == wanted:
                return [i]
        raise WeatherError(f"the forecast doesn't reach {d.capitalize()} yet")
    try:
        wanted_date = date.fromisoformat(d)
    except ValueError:
        wanted_date = None
    if wanted_date is not None:
        for i, x in enumerate(days):
            if x["date"] == wanted_date:
                return [i]
        raise WeatherError(f"I only have the forecast for the next {len(days)} days")
    raise WeatherError(f"I don't know which day {day!r} is. Use today, tomorrow, a weekday name, weekend or week")


def report(name: str, data: dict, day: str, celsius: bool) -> str:
    days = _days(data)
    d = (day or "").strip().lower()
    lines = [f"Weather for {name}:"]
    if d in ("", "today", "now", "right now", "tonight", "currently", "current"):
        current = _current_line(data, celsius)
        if current:
            lines.append(current)
        if days:
            lines.append(_day_line(days[0], _day_label(days[0], 0), celsius))
        if len(lines) == 1:
            raise WeatherError("the weather service sent back no forecast")
        return "\n".join(lines)
    if not days:
        raise WeatherError("the weather service sent back no forecast")
    for i in _pick_days(day, days):
        lines.append(_day_line(days[i], _day_label(days[i], i), celsius))
    return "\n".join(lines)


# ---------- the tool ----------

@tool(
    "get_weather",
    "Get the weather: current conditions and the daily forecast (high, low, chance of rain). Use for "
    "'what's the weather', 'will it rain tomorrow', 'how cold is it in Chicago', 'what's the weather this "
    "week'. Leave place empty for his home location; only fill it when he names a city.",
    {
        "place": {"type": "string",
                  "description": "A city he named, like 'Chicago' or 'Springfield, IL'. Leave empty for his home."},
        "day": {"type": "string",
                "description": "today (default, includes right now), tomorrow, a weekday like friday, "
                               "weekend, or week for the next 7 days"},
    },
)
def get_weather(ctx, place: str = "", day: str = "") -> str:
    cfg = settings(ctx)
    place = (place or "").strip()
    if not place:
        home = cfg.get("location")
        if isinstance(home, dict):
            lat, lon = home.get("lat", home.get("latitude")), home.get("lon", home.get("longitude"))
            home = f"{lat}, {lon}" if lat is not None and lon is not None else ""
        place = str(home or "").strip()
    if not place:
        return ("No place was given and no home location is set (tools.weather.location is empty). "
                "Ask him which city he wants the weather for. (He can set his home city in config.local.yaml.)")
    try:
        name, lat, lon = geocode(place, cfg)
        data = forecast(lat, lon, cfg)
        return report(name, data, day, _celsius(cfg))
    except WeatherError as e:
        return f"error: {e}"
