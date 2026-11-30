"""
news_module.py
--------------
Top headlines from Google News RSS (free, no key). Only headlines and the
source name are read out, never full articles.
"""

import xml.etree.ElementTree as ET

from modules.http_util import ServiceError, get_text

URL = "https://news.google.com/rss"
SEARCH_URL = "https://news.google.com/rss/search"
REGION = {"hl": "en-IN", "gl": "IN", "ceid": "IN:en"}


def parse_headlines(xml_text, count=5):
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        raise ServiceError("The news service sent an unreadable answer.")
    found = []
    for item in root.findall("./channel/item")[:count]:
        title = (item.findtext("title") or "").strip()
        if not title:
            continue
        source = (item.findtext("source") or "").strip()
        if not source and " - " in title:
            title, source = title.rsplit(" - ", 1)
        elif source and title.endswith(" - " + source):
            title = title[: -len(source) - 3]
        found.append({"title": title, "source": source})
    return found


def headlines(topic=None, count=5):
    xml_text = get_text(SEARCH_URL, {"q": topic, **REGION}) if topic else get_text(URL, REGION)
    items = parse_headlines(xml_text, count)
    if not items:
        raise ServiceError("I found no news" + (f" about {topic}." if topic else "."))
    return items


def headlines_text(items, topic=None):
    lines = [f"{i}. {h['title']}" + (f", from {h['source']}" if h["source"] else "")
             for i, h in enumerate(items, 1)]
    intro = f"Here are the top headlines about {topic}: " if topic else "Here are the top headlines: "
    return intro + ". ".join(lines) + "."
