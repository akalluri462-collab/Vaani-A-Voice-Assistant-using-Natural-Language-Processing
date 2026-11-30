"""
tts_module.py
-------------
Text-to-speech: turns the assistant's answer into an MP3, so the app talks back.

Engines (both need internet, neither needs an API key):
  * gtts - Google Translate voice (one voice)
  * edge - Microsoft Edge neural voices (male and female, adjustable speed)
If the chosen engine fails, the other one is tried automatically.
"""

import asyncio
import io
import re

from modules.config import DEFAULT_LANGUAGE, LANGUAGES

ENGINES = {"gtts": "_gtts", "edge": "_edge"}


def clean_for_speech(text, max_chars=900):
    """Remove markdown, links, emojis and symbols that sound bad when read aloud."""
    t = text or ""
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"[*_`#>|~]+", "", t)
    t = re.sub(r"^\s*[-\u2022]\s+", "", t, flags=re.M)
    t = (t.replace("\u20b9", " rupees ").replace("Rs.", "rupees ").replace("$", " dollars ")
          .replace("\u00b0C", " degrees Celsius").replace("\u00b0F", " degrees Fahrenheit")
          .replace("%", " percent").replace("&", " and ").replace("/", " per "))
    t = re.sub(r"[\U00010000-\U0010FFFF\u2600-\u27BF\uFE0F\u2190-\u21FF]", "", t)
    t = re.sub(r"\s*\n+\s*", ". ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"(\.\s*){2,}", ". ", t)
    if len(t) > max_chars:
        cut = t[:max_chars]
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        t = cut[:end + 1] if end > 100 else cut
    return t.strip()


def _gtts(text, cfg, speed=1.0, gender="female"):
    from gtts import gTTS
    buffer = io.BytesIO()
    gTTS(text=text, lang=cfg["tts"], tld="co.in", slow=speed < 0.9).write_to_fp(buffer)
    return buffer.getvalue()


def _edge(text, cfg, speed=1.0, gender="female"):
    import edge_tts
    voice = cfg["voices"].get(gender) or cfg["voices"]["female"]
    rate = f"{round((speed - 1) * 100):+d}%"

    async def run():
        data = bytearray()
        async for chunk in edge_tts.Communicate(text, voice, rate=rate).stream():
            if chunk["type"] == "audio":
                data.extend(chunk["data"])
        return bytes(data)

    return asyncio.run(run())


def synthesize(text, language_name=DEFAULT_LANGUAGE, engine="gtts", gender="female", speed=1.0):
    """Return (audio_bytes, mime_type, error). Never raises."""
    cfg = LANGUAGES.get(language_name) or LANGUAGES[DEFAULT_LANGUAGE]
    spoken = clean_for_speech(text)
    if not spoken:
        return None, "audio/mpeg", "There is nothing to speak."
    problems = []
    for name in [engine] + [e for e in ENGINES if e != engine]:
        try:
            data = globals()[ENGINES[name]](spoken, cfg, speed, gender)
            if data:
                return data, "audio/mpeg", None
            problems.append(f"{name}: empty audio")
        except ImportError:
            problems.append(f"{name}: library not installed")
        except Exception as exc:
            problems.append(f"{name}: {exc}")
    return None, "audio/mpeg", "Voice reply is not available right now (" + "; ".join(problems) + ")."
