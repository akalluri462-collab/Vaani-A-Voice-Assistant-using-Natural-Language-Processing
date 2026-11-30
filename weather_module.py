"""
weather_module.py
-----------------
Weather for any city from Open-Meteo (free, no API key): current conditions,
today's high and low, rain chance, a simple "do I need an umbrella" rule and
tomorrow's outlook. geocode() also returns the city's time zone.
"""

from modules.http_util import ServiceError, get_json

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "foggy", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "freezing drizzle", 57: "freezing drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 66: "freezing rain", 67: "freezing rain", 71: "light snow",
    73: "snow", 75: "heavy snow", 77: "snow grains", 80: "rain showers",
    81: "rain showers", 82: "heavy rain showers", 85: "snow showers",
    86: "heavy snow showers", 95: "a thunderstorm", 96: "a thunderstorm with hail",
    99: "a thunderstorm with hail",
}


def geocode(place):
    data = get_json(GEOCODE_URL, {"name": place, "count": 1, "language": "en", "format": "json"})
    results = data.get("results") or []
    if not results:
        raise ServiceError(f"I could not find a place called {place}. Try a bigger nearby city.")
    top = results[0]
    label = ", ".join(p for p in (top.get("name"), top.get("admin1"), top.get("country")) if p)
    return {"lat": top["latitude"], "lon": top["longitude"], "label": label,
            "name": top.get("name", place), "timezone": top.get("timezone"),
            "country": top.get("country"), "state": top.get("admin1")}


def describe(code):
    return WEATHER_CODES.get(int(code), "unclear weather")


def weather_text(name, data):
    """One short paragraph from the Open-Meteo answer."""
    current, daily = data.get("current") or {}, data.get("daily") or {}
    if "temperature_2m" not in current or not daily.get("time"):
        raise ServiceError("The weather service sent no data.")

    def day(key, i, default=0):
        values = daily.get(key) or []
        return values[i] if i < len(values) and values[i] is not None else default

    temp, feels = current["temperature_2m"], current.get("apparent_temperature", current["temperature_2m"])
    sky = describe(current.get("weather_code", 0))
    chance, rain = day("precipitation_probability_max", 0), day("precipitation_sum", 0)
    parts = [f"Right now in {name} it is {temp:.0f} degrees Celsius with {sky}"
             + (f", feeling like {feels:.0f}." if abs(feels - temp) >= 2 else ".")]
    parts.append(f"Today's high is {day('temperature_2m_max', 0):.0f} and the low is "
                 f"{day('temperature_2m_min', 0):.0f}, with a {chance:.0f} percent chance of rain.")
    parts.append("Carry an umbrella." if chance >= 50 or rain >= 2 else "You will not need an umbrella.")
    if len(daily["time"]) > 1:
        parts.append(f"Tomorrow: {describe(day('weather_code', 1))}, between "
                     f"{day('temperature_2m_min', 1):.0f} and {day('temperature_2m_max', 1):.0f} degrees.")
    return " ".join(parts)


def weather_report(place):
    where = geocode(place)
    data = get_json(FORECAST_URL, {
        "latitude": where["lat"], "longitude": where["lon"], "timezone": "auto",
        "forecast_days": 3,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,"
                 "precipitation_sum,weather_code"})
    return {"place": where["label"], "text": weather_text(where["name"], data), "raw": data}
