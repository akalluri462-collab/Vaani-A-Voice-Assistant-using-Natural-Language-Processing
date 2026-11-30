"""
timeparse_module.py
-------------------
Understands time expressions in spoken English (temporal NLP):

    "10 minutes", "an hour and a half"            -> a duration in seconds
    "in 30 minutes", "at 6 pm", "tomorrow at 9"   -> a date and time
"""

import re
from datetime import datetime, time, timedelta

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "ninety": 90,
}
UNIT = r"(?:hours?|hrs?|minutes?|mins?|seconds?|secs?)"
DURATION_RE = re.compile(rf"(\d+(?:\.\d+)?)\s*({UNIT})\b")
IN_DURATION_RE = re.compile(rf"\bin\s+\d+(?:\.\d+)?\s*{UNIT}(?:\s+and\s+\d+\s*{UNIT})?")
CLOCK_AMPM_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b")
CLOCK_24_RE = re.compile(r"\bat\s+(\d{1,2}):(\d{2})\b(?!\s*(?:am|pm))")
AT_HOUR_RE = re.compile(r"\bat\s+(\d{1,2})\b(?!\s*:|\s*(?:am|pm|hours?|minutes?|mins?|seconds?))")


def normalize(text):
    """Lower-case and turn spoken forms into digits."""
    t = (text or "").lower()
    t = re.sub(r"\b([ap])\.\s?m\b\.?", r"\1m", t)                      # p.m. -> pm
    t = re.sub(r"\bhalf an hour\b|\ba half hour\b", "30 minutes", t)
    t = re.sub(r"\ban hour and a half\b|\bhour and a half\b", "90 minutes", t)
    t = re.sub(r"\bquarter of an hour\b|\ba quarter hour\b", "15 minutes", t)
    t = re.sub(r"\b(?:an|a)\s+(hour|minute|second)\b", r"1 \1", t)
    for word, number in NUMBER_WORDS.items():
        t = re.sub(rf"\b{word}\b", str(number), t)
    t = re.sub(r"\b([2-9]0)\s+([1-9])\b", lambda m: str(int(m[1]) + int(m[2])), t)
    return t


def parse_duration(text):
    """Total seconds in the text ('1 hour 30 minutes' = 5400), or None."""
    total, found = 0.0, False
    for amount, unit in DURATION_RE.findall(normalize(text)):
        found = True
        value = float(amount)
        if unit.startswith(("hour", "hr")):
            total += value * 3600
        elif unit.startswith("min"):
            total += value * 60
        else:
            total += value
    return int(total) if found and total > 0 else None


def clock_candidates(text):
    """Possible (hour, minute) times of day named in the text."""
    t = normalize(text)
    m = CLOCK_AMPM_RE.search(t)
    if m:
        hour, minute, ampm = int(m[1]), int(m[2] or 0), m[3]
        if 1 <= hour <= 12 and minute < 60:
            hour = hour % 12 + (12 if ampm == "pm" else 0)
            return [(hour, minute)]
        return []
    m = CLOCK_24_RE.search(t)
    if m and int(m[1]) < 24 and int(m[2]) < 60:
        return [(int(m[1]), int(m[2]))]
    m = AT_HOUR_RE.search(t)
    if m and int(m[1]) <= 24:
        hour = int(m[1]) % 24
        if "tonight" in t or "evening" in t:
            return [((hour % 12) + 12, 0)]
        if hour == 0 or hour > 12:
            return [(hour, 0)]
        return [(hour, 0), (hour + 12, 0)]
    return []


def parse_when(text, now=None):
    """A datetime for 'in 30 minutes', 'at 6 pm', 'tomorrow at 9 am', or None."""
    now = now or datetime.now()
    t = normalize(text)
    in_part = IN_DURATION_RE.search(t)
    if in_part:
        seconds = parse_duration(in_part.group(0))
        if seconds:
            return now + timedelta(seconds=seconds)
    options = clock_candidates(t)
    if not options:
        return None
    day = now.date() + timedelta(days=1 if "tomorrow" in t else 0)
    times = [datetime.combine(day, time(h, m)) for h, m in options]
    if "tomorrow" in t:
        return min(times)
    future = [x for x in times if x > now]
    return min(future) if future else min(times) + timedelta(days=1)


def strip_time_phrases(text):
    """Remove the time words so the rest can be used as a reminder message."""
    t = normalize(text)
    t = IN_DURATION_RE.sub(" ", t)
    t = re.sub(r"\bat\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b", " ", t)
    t = re.sub(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", " ", t)
    t = re.sub(r"\b(tomorrow|tonight|today|please)\b", " ", t)
    return re.sub(r"\s+", " ", t).strip(" ,.!?")


def format_duration(seconds):
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    parts = []
    if hours:
        parts.append(f"{hours} hour{'s' if hours != 1 else ''}")
    if minutes:
        parts.append(f"{minutes} minute{'s' if minutes != 1 else ''}")
    if secs and not hours:
        parts.append(f"{secs} second{'s' if secs != 1 else ''}")
    return " ".join(parts) or "0 seconds"


def describe_when(due, now=None):
    """'today at 6:00 PM', 'tomorrow at 9:00 AM', 'on Monday 16 November at ...'."""
    now = now or datetime.now()
    clock = due.strftime("%I:%M %p").lstrip("0")
    delta_days = (due.date() - now.date()).days
    if delta_days == 0:
        return f"today at {clock}"
    if delta_days == 1:
        return f"tomorrow at {clock}"
    return f"on {due:%A} {due.day} {due:%B} at {clock}"
