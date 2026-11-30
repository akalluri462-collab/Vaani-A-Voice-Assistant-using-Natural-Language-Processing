"""
clock_module.py
---------------
Time and date, including the time in any city (Open-Meteo geocoding gives the
city's time zone, Python's zoneinfo does the rest).
"""

from datetime import datetime

from modules import weather_module
from modules.http_util import ServiceError


def fmt_time(moment):
    return moment.strftime("%I:%M %p").lstrip("0")


def time_text(now=None):
    return f"It is {fmt_time(now or datetime.now())}."


def date_text(now=None):
    now = now or datetime.now()
    return f"Today is {now:%A}, {now.day} {now:%B %Y}."


def time_in_place(place):
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    where = weather_module.geocode(place)
    if not where.get("timezone"):
        raise ServiceError(f"I could not find the time zone of {place}.")
    try:
        moment = datetime.now(ZoneInfo(where["timezone"]))
    except ZoneInfoNotFoundError:
        raise ServiceError("The time zone database is missing. Run: pip install tzdata")
    return f"It is {fmt_time(moment)} in {where['name']}, on {moment:%A}."
