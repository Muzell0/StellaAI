"""The weather tool. Everything talks to a tiny fake Open-Meteo on this PC, never the real one."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.tools import ToolBox  # noqa: E402
from stella.tools import weather  # noqa: E402

# 2026-12-16 is a Wednesday.
DAILY_DATES = ["2026-12-16", "2026-12-17", "2026-12-18", "2026-12-19", "2026-12-20", "2026-12-21", "2026-12-22"]

PLACES = {
    "testville": {"name": "Testville", "latitude": 39.78, "longitude": -89.65,
                  "admin1": "Illinois", "country": "United States", "country_code": "US"},
    "philadelphia": {"name": "Philadelphia", "latitude": 39.95, "longitude": -75.16,
                     "admin1": "Pennsylvania", "country": "United States", "country_code": "US"},
}
SPRINGFIELDS = [
    {"name": "Springfield", "latitude": 41.0, "longitude": -96.0, "admin1": "Nebraska",
     "country": "United States", "country_code": "US"},
    {"name": "Springfield", "latitude": 39.78, "longitude": -89.65, "admin1": "Illinois",
     "country": "United States", "country_code": "US"},
]


def forecast_body(params: dict) -> dict:
    f = params.get("temperature_unit") == "fahrenheit"
    temp = (lambda c: c * 9 / 5 + 32) if f else (lambda c: c)
    return {
        "timezone": "America/New_York",
        "current": {"time": "2026-12-16T09:00", "temperature_2m": temp(5), "apparent_temperature": temp(2),
                    "relative_humidity_2m": 62, "weather_code": 2,
                    "wind_speed_10m": 9 if params.get("wind_speed_unit") == "mph" else 14},
        "daily": {
            "time": DAILY_DATES,
            "weather_code": [2, 63, 0, 71, 3, 95, 45],
            "temperature_2m_max": [temp(c) for c in (7, 9, 4, 0, 2, 12, 6)],
            "temperature_2m_min": [temp(c) for c in (-1, 4, -3, -5, -2, 6, 1)],
            "precipitation_probability_max": [10, 85, 0, 60, 15, 70, 20],
        },
    }


class FakeOpenMeteo(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        parts = urlparse(self.path)
        params = {k: v[0] for k, v in parse_qs(parts.query).items()}
        self.server.requests.append((parts.path, params))
        if self.server.fail:
            return self._send(500, {"error": True, "reason": "broken on purpose"})
        if parts.path == "/v1/search":
            name = params.get("name", "").lower()
            results = SPRINGFIELDS if name == "springfield" else ([PLACES[name]] if name in PLACES else [])
            body = {"results": results[: int(params.get("count", 1))]} if results else {"generationtime_ms": 0.1}
            return self._send(200, body)
        if parts.path == "/v1/forecast":
            return self._send(200, forecast_body(params))
        self._send(404, {"error": True})

    def _send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenMeteo)
    srv.requests = []
    srv.fail = False
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    weather._geo_cache.clear()
    yield srv
    srv.shutdown()
    srv.server_close()
    weather._geo_cache.clear()


def box(server, **weather_cfg):
    base = f"http://127.0.0.1:{server.server_address[1]}"
    cfg = {"geocode_url": f"{base}/v1/search", "forecast_url": f"{base}/v1/forecast", **weather_cfg}
    return ToolBox({"groups": ["weather"], "weather": cfg})


def forecast_params(server) -> dict:
    return [p for path, p in server.requests if path == "/v1/forecast"][-1]


def test_weather_is_a_default_group():
    assert "get_weather" in ToolBox({}).tools
    assert "get_weather" not in ToolBox({"groups": ["timers"]}).tools


def test_current_weather(server):
    out = box(server).run("get_weather", {"place": "Philadelphia"})
    assert out.startswith("Weather for Philadelphia, Pennsylvania, United States:")
    assert "Right now: 41°F (feels like 36°F), partly cloudy, wind 9 mph, humidity 62%" in out
    assert "Today (Wednesday): partly cloudy, high 45°F, low 30°F, 10% chance of rain" in out
    p = forecast_params(server)
    assert p["latitude"] == "39.95" and p["longitude"] == "-75.16"
    assert p["temperature_unit"] == "fahrenheit" and p["wind_speed_unit"] == "mph"
    assert "weather_code" in p["current"] and "precipitation_probability_max" in p["daily"]


def test_tomorrow(server):
    out = box(server).run("get_weather", {"place": "Philly", "day": "tomorrow"})
    assert "Tomorrow (Thursday): rain, high 48°F, low 39°F, 85% chance of rain" in out
    assert "Right now" not in out and "Today" not in out


def test_weekday_name(server):
    out = box(server).run("get_weather", {"place": "Philadelphia", "day": "Saturday"})
    assert "Saturday Dec 19: light snow, high 32°F, low 23°F, 60% chance of rain" in out


def test_week(server):
    out = box(server).run("get_weather", {"place": "Philadelphia", "day": "week"})
    lines = out.splitlines()
    assert len(lines) == 1 + 7
    assert lines[1].startswith("Today (Wednesday)") and lines[2].startswith("Tomorrow (Thursday)")
    assert "Monday Dec 21: thunderstorms" in out
    assert "Tuesday Dec 22: foggy" in out


def test_celsius(server):
    out = box(server, units="celsius").run("get_weather", {"place": "Philadelphia"})
    assert "Right now: 5°C (feels like 2°C), partly cloudy, wind 14 km/h" in out
    p = forecast_params(server)
    assert p["temperature_unit"] == "celsius" and p["wind_speed_unit"] == "kmh"


def test_place_from_config(server):
    out = box(server, location="Testville").run("get_weather", {})
    assert out.startswith("Weather for Testville, Illinois, United States:")
    assert server.requests[0][0] == "/v1/search"
    assert server.requests[0][1]["name"] == "Testville"


def test_config_coordinates_skip_geocoding(server):
    out = box(server, location="39.78, -89.65").run("get_weather", {"day": "tomorrow"})
    assert "Tomorrow (Thursday)" in out
    assert [path for path, _ in server.requests] == ["/v1/forecast"]
    assert forecast_params(server)["latitude"] == "39.78"


def test_state_picks_the_right_town(server):
    out = box(server).run("get_weather", {"place": "Springfield, IL"})
    assert out.startswith("Weather for Springfield, Illinois, United States:")
    assert forecast_params(server)["latitude"] == "39.78"


def test_geocoding_is_cached(server):
    b = box(server)
    b.run("get_weather", {"place": "Philadelphia"})
    b.run("get_weather", {"place": "philadelphia", "day": "tomorrow"})
    assert [path for path, _ in server.requests].count("/v1/search") == 1


def test_no_place_configured(server):
    out = box(server).run("get_weather", {})
    assert "Ask him which city" in out
    assert server.requests == []


def test_unknown_place(server):
    out = box(server).run("get_weather", {"place": "Nowheresville"})
    assert out.startswith("error:") and "Nowheresville" in out


def test_unknown_day(server):
    out = box(server).run("get_weather", {"place": "Philadelphia", "day": "the day after never"})
    assert out.startswith("error:") and "today, tomorrow" in out


def test_server_error(server):
    server.fail = True
    out = box(server).run("get_weather", {"place": "Philadelphia"})
    assert out == "error: the weather service isn't answering right now (HTTP 500)"


def test_service_unreachable():
    cfg = {"geocode_url": "http://127.0.0.1:9/v1/search", "forecast_url": "http://127.0.0.1:9/v1/forecast",
           "timeout_seconds": 15}  # Windows tries a closed port for 2 seconds before it says no
    out = ToolBox({"groups": ["weather"], "weather": cfg}).run("get_weather", {"place": "Philadelphia"})
    assert out.startswith("error: I couldn't reach the weather service")


def test_weather_codes_in_words():
    assert weather.describe(0) == "clear sky"
    assert weather.describe(65) == "heavy rain"
    assert weather.describe(99) == "thunderstorms with heavy hail"
    assert weather.describe(12345) == "unknown conditions"
    assert weather.describe(None) == "unknown conditions"
