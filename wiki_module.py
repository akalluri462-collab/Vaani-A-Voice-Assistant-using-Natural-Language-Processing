"""
wiki_module.py
--------------
Facts from Wikipedia (free, no key): search for the best article, then read its
short summary. Works in many languages (te.wikipedia.org, hi.wikipedia.org...).
"""

import re
from urllib.parse import quote

from modules.http_util import ServiceError, get_json

HEADERS = {"User-Agent": "VaaniAssistant/1.0 (student project)"}


def sentences(text, count=2):
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return " ".join(parts[:count]).strip()


def search_title(query, lang="en"):
    data = get_json(f"https://{lang}.wikipedia.org/w/api.php",
                    {"action": "opensearch", "search": query, "limit": 1,
                     "namespace": 0, "format": "json"}, headers=HEADERS)
    try:
        return data[1][0]
    except (IndexError, TypeError):
        return None


def summary(query, lang="en", count=2):
    """Return {'title', 'text'} or raise ServiceError if nothing is found."""
    title = search_title(query, lang)
    if not title:
        raise ServiceError(f"I could not find anything about {query} on Wikipedia.")
    data = get_json(f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/"
                    + quote(title.replace(" ", "_")), headers=HEADERS)
    text = sentences(data.get("extract", ""), count)
    if not text:
        raise ServiceError(f"I found {title} but it has no summary.")
    return {"title": data.get("title", title), "text": text}
