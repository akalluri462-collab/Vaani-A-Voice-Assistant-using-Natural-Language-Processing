"""
context_module.py
-----------------
Entity extraction for everyday requests (regex + temporal NLP):

  calc      "what is 15 percent of 240"       convert  "100 dollars in rupees"
  duration  "10 minutes"                      place    "weather in Tokyo"
  name      "my name is Rahul"                city     "I live in Pune"
  list_add  "add milk to my shopping list"    note     "take a note: buy milk"
  reminder  "remind me to call mom at 6 pm"   news_topic, wiki_topic
"""

import re

from modules.calc_module import extract_math
from modules.convert_module import parse_conversion
from modules.timeparse_module import parse_duration, parse_when, strip_time_phrases

NAME_RE = re.compile(r"\b(?:my name is|you can call me|call me)\s+([A-Za-z][A-Za-z\-]{1,20})\b", re.I)
NAME_STOP = {"at", "in", "on", "later", "back", "when", "if", "now", "tomorrow", "today",
             "tonight", "please", "up", "maybe", "soon", "a", "the", "after", "before"}
CITY_RE = re.compile(r"\bi\s+(?:live|stay|am staying|am living)\s+in\s+([A-Za-z][A-Za-z ]{1,25}?)"
                     r"(?=[.,!?]|$|\s+and\b|\s+but\b)|\bi\s+am\s+from\s+([A-Za-z][A-Za-z ]{1,25}?)"
                     r"(?=[.,!?]|$|\s+and\b|\s+but\b)|\bmy (?:home )?city is\s+([A-Za-z][A-Za-z ]{1,25}?)(?=[.,!?]|$)", re.I)
PLACE_CAPS_RE = re.compile(r"\b(?:in|at|for|near|of)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)")
PLACE_LOWER_RE = re.compile(r"\b(?:weather|forecast|temperature|time|news|rain)\s+(?:like\s+)?(?:in|at|for|of)\s+"
                            r"([a-z][a-z ]{1,25}?)(?=\s+(?:today|tomorrow|now|right now|please|tonight|this)\b|[?.!,]|$)", re.I)
NOT_PLACES = {"January", "February", "March", "April", "May", "June", "July", "August",
              "September", "October", "November", "December", "Monday", "Tuesday",
              "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "English",
              "Telugu", "Hindi", "I", "Google", "Wikipedia"}
LIST_ADD_RE = re.compile(r"\badd\s+(.+?)\s+to\s+(?:my\s+|the\s+)?(?:(shopping|grocery|to[- ]?do|task|packing)\s+)?list\b", re.I)
NOTE_RE = re.compile(r"\b(?:take a note|make a note|note down|note that|write down|save a note|"
                     r"jot down|remember that)\s*(?:that|:|,)?\s*(.+)", re.I)
REMINDER_RE = re.compile(r"\bremind me\s+(?:to|about|that)?\s*(.+)", re.I)
NEWS_TOPIC_RES = [re.compile(r"\bnews\s+(?:about|on|for|regarding)\s+(.+?)[?.!]*$", re.I),
                  re.compile(r"\b(?:latest|top)\s+(.+?)\s+news\b", re.I)]
WIKI_RE = re.compile(r"^(?:who is|who was|who are|what is|what are|what was|tell me about|"
                     r"explain|define|information about|information on)\s+(?:a |an |the )?(.+?)[?.!]*$", re.I)


def find_place(text):
    for match in PLACE_CAPS_RE.finditer(text or ""):
        name = match.group(1).strip()
        if name not in NOT_PLACES:
            return name
    match = PLACE_LOWER_RE.search(text or "")
    return match.group(1).strip().title() if match else None


def extract_entities(text, now=None):
    text = text or ""
    entities = {}

    calc = extract_math(text)
    if calc:
        entities["calc"] = calc
    conversion = parse_conversion(text)
    if conversion:
        entities["convert"] = conversion

    duration = parse_duration(text)
    if duration:
        entities["duration"] = duration

    place = find_place(text)
    if place:
        entities["place"] = place

    name = NAME_RE.search(text)
    if name and name.group(1).lower() not in NAME_STOP:
        entities["name"] = name.group(1).capitalize()
    city = CITY_RE.search(text)
    if city:
        entities["city"] = next(g for g in city.groups() if g).strip().title()

    item = LIST_ADD_RE.search(text)
    if item:
        kind = (item.group(2) or "to-do").lower()
        entities["list_add"] = {"item": item.group(1).strip(" ,.!?"),
                                "list": "shopping" if kind in ("shopping", "grocery") else "to-do"}

    note = NOTE_RE.search(text)
    if note:
        entities["note"] = note.group(1).strip(" ,.!?")

    reminder = REMINDER_RE.search(text)
    wake = re.search(r"\b(?:wake me up|set (?:an? )?alarm)\b", text, re.I)
    if reminder or wake:
        body = strip_time_phrases(reminder.group(1)) if reminder else "alarm"
        entities["reminder"] = {"text": body or "your reminder",
                                "when": parse_when(text, now)}

    for pattern in NEWS_TOPIC_RES:
        topic = pattern.search(text)
        if topic:
            entities["news_topic"] = topic.group(1).strip()
            break

    wiki = WIKI_RE.match(text.strip())
    if wiki and len(wiki.group(1)) < 60:
        entities["wiki_topic"] = wiki.group(1).strip()
    return entities
