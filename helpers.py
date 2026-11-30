"""Shared fake data for the tests. No real internet is used anywhere."""

import os
import sys
from contextlib import ExitStack
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CITIES = {
    "tokyo": {"name": "Tokyo", "admin1": "Tokyo", "country": "Japan", "latitude": 35.69,
              "longitude": 139.69, "timezone": "Asia/Tokyo"},
    "hyderabad": {"name": "Hyderabad", "admin1": "Telangana", "country": "India",
                  "latitude": 17.38, "longitude": 78.48, "timezone": "Asia/Kolkata"},
    "pune": {"name": "Pune", "admin1": "Maharashtra", "country": "India",
             "latitude": 18.52, "longitude": 73.85, "timezone": "Asia/Kolkata"},
}
WEATHER = {"current": {"temperature_2m": 28.4, "apparent_temperature": 31.2, "weather_code": 2,
                       "relative_humidity_2m": 70, "wind_speed_10m": 9},
           "daily": {"time": ["2026-11-17", "2026-11-18", "2026-11-19"],
                     "temperature_2m_max": [32, 31, 30], "temperature_2m_min": [24, 23, 22],
                     "precipitation_probability_max": [70, 20, 10],
                     "precipitation_sum": [5, 0, 0], "weather_code": [63, 1, 0]}}
RATES = {"amount": 1.0, "base": "USD", "date": "2026-11-13", "rates": {"INR": 88.5}}
WIKI_SEARCH = ["sundar pichai", ["Sundar Pichai"], [""], ["https://en.wikipedia.org/wiki/Sundar_Pichai"]]
WIKI_PAGE = {"title": "Sundar Pichai",
             "extract": "Pichai Sundararajan is an Indian-American business executive. He is the CEO "
                        "of Alphabet. He was born in Madurai."}
NEWS_XML = """<rss><channel><title>Top stories</title>
<item><title>Big event happens - The Hindu</title><source url="x">The Hindu</source></item>
<item><title>Another story - BBC News</title></item>
<item><title>Third story</title></item></channel></rss>"""

GEMINI_OK = {"candidates": [{"content": {"parts": [{"text": "Spoken answer"}]}}]}


def fake_get_json(url, params=None, headers=None, timeout=20):
    params = params or {}
    if "geocoding" in url:
        city = CITIES.get(str(params.get("name", "")).lower())
        return {"results": [city]} if city else {}
    if "open-meteo" in url:
        return WEATHER
    if "frankfurter" in url:
        return RATES
    if "wikipedia.org/w/api.php" in url:
        return WIKI_SEARCH
    if "wikipedia.org/api/rest_v1" in url:
        return WIKI_PAGE
    raise AssertionError("unexpected URL " + url)


def network():
    """Patch every module that calls get_json / get_text with fake answers."""
    stack = ExitStack()
    for target in ("weather_module", "convert_module", "wiki_module"):
        stack.enter_context(mock.patch(f"modules.{target}.get_json", fake_get_json))
    stack.enter_context(mock.patch("modules.news_module.get_text", return_value=NEWS_XML))
    return stack
