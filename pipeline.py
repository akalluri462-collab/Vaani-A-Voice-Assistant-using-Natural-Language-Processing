"""
pipeline.py
-----------
The brain of Vaani. process_message() takes the user's text (already converted
from speech) and returns the answer text.

    text -> NLP (clean, spell-fix, tokens, stems...) -> entities -> intent -> sentiment
         -> route
              tools    time, date, weather, news, calculator, converter, timers,
                       reminders, alarms, notes, to-do lists, remembering your name
              chat     any other question: AI model (free Gemini / Groq / OpenRouter)
                       with memory, optional Google Search, backup providers
              offline  Wikipedia + canned small talk when there is no AI key
         -> reply, in the user's language

The app then turns the reply into speech (tts_module).
"""

import random
from datetime import datetime

from modules import clock_module, convert_module, llm_module, news_module, weather_module, wiki_module
from modules.analysis_module import detect_script
from modules.config import AUTO, DEFAULT_LANGUAGE, LANGUAGES, SCRIPT_TO_LANGUAGE
from modules.context_module import extract_entities
from modules.http_util import ServiceError
from modules.intent_module import detect_intent, get_rule_vocabulary
from modules.nlp_module import preprocess_text, warm_up as warm_up_nlp
from modules.sentiment_module import analyze_sentiment, warm_up as warm_up_sentiment
from modules.timeparse_module import describe_when, format_duration

TOOL_INTENTS = {"time_query", "date_query", "weather", "news", "calculate", "convert",
                "timer_set", "timer_show", "timer_cancel", "reminder_set", "reminder_show",
                "reminder_clear", "note_add", "note_show", "note_clear", "todo_add",
                "todo_show", "todo_clear", "remember_profile"}

GREETING = {
    "English": ["Hi{n}! How can I help?", "Hello{n}! What can I do for you?", "Hey{n}! I'm all ears."],
    "Telugu": ["నమస్కారం{n}! నేను మీకు ఎలా సహాయం చేయగలను?"],
    "Hindi": ["नमस्ते{n}! मैं आपकी कैसे मदद कर सकती हूँ?"],
    "Tamil": ["வணக்கம்{n}! நான் எப்படி உதவலாம்?"],
    "Kannada": ["ನಮಸ್ಕಾರ{n}! ನಾನು ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?"],
    "Marathi": ["नमस्कार{n}! मी कशी मदत करू?"],
    "Malayalam": ["നമസ്കാരം{n}! ഞാൻ എങ്ങനെ സഹായിക്കണം?"],
    "Gujarati": ["નમસ્તે{n}! હું કેવી રીતે મદદ કરું?"],
    "Bengali": ["নমস্কার{n}! আমি কীভাবে সাহায্য করতে পারি?"],
}
THANKS = {"English": ["You're welcome!", "Anytime!", "Happy to help!"],
          "Telugu": ["ధన్యవాదాలు! మరేదైనా కావాలా?"], "Hindi": ["धन्यवाद! और कुछ चाहिए?"],
          "Tamil": ["நன்றி! வேறு ஏதாவது வேண்டுமா?"], "Kannada": ["ಧನ್ಯವಾದಗಳು! ಇನ್ನೇನಾದರೂ ಬೇಕೆ?"],
          "Marathi": ["धन्यवाद! आणखी काही हवे आहे का?"], "Malayalam": ["നന്ദി! മറ്റെന്തെങ്കിലും വേണോ?"],
          "Gujarati": ["આભાર! બીજું કંઈ જોઈએ?"], "Bengali": ["ধন্যবাদ! আর কিছু লাগবে?"]}
FAREWELL = {"English": ["Goodbye! Talk to you soon.", "See you later!", "Bye! Have a great day."],
            "Telugu": ["సరే, మళ్ళీ కలుద్దాం!"], "Hindi": ["ठीक है, फिर मिलेंगे!"],
            "Tamil": ["சரி, மீண்டும் சந்திப்போம்!"], "Kannada": ["ಸರಿ, ಮತ್ತೆ ಭೇಟಿಯಾಗೋಣ!"],
            "Marathi": ["ठीक आहे, पुन्हा भेटू!"], "Malayalam": ["ശരി, വീണ്ടും കാണാം!"],
            "Gujarati": ["સારું, ફરી મળીશું!"], "Bengali": ["ঠিক আছে, আবার দেখা হবে!"]}
JOKES = [
    "Why don't scientists trust atoms? Because they make up everything.",
    "I told my computer I needed a break, and now it won't stop sending me vacation ads.",
    "Why did the scarecrow win an award? He was outstanding in his field.",
    "What do you call a fake noodle? An impasta.",
    "Why was the math book sad? It had too many problems.",
    "I'm reading a book about anti-gravity. It's impossible to put down.",
    "Why do programmers prefer dark mode? Because light attracts bugs.",
    "What did the ocean say to the beach? Nothing, it just waved.",
]
HELP_TEXT = ("I can chat about almost anything, and I can set timers, alarms and reminders, "
             "keep notes and to-do lists, check the weather, the time anywhere in the world "
             "and the latest news, convert units and currencies, do maths, and look things up "
             "on Wikipedia. Just ask, for example: set a timer for ten minutes, or what is "
             "fifteen percent of two forty.")
ABOUT_TEXT = ("I'm Vaani, your voice assistant. You talk, I answer. I can chat, set timers and "
              "reminders, check the weather and news, do maths and conversions, and more.")
OFFLINE_CHAT = ("I need a free AI key to chat about everything. Meanwhile I can set timers, "
                "reminders and notes, check the weather, time and news, convert units and do "
                "maths, and look things up on Wikipedia.")

_cache = {"vocab": None}


def get_vocabulary():
    if _cache["vocab"] is None:
        _cache["vocab"] = get_rule_vocabulary()
    return _cache["vocab"]


def warm_up_all():
    warm_up_nlp()
    warm_up_sentiment()


def reply_language_for(selected, script):
    """The language of the reply: the chosen one, or (Auto) the script the user spoke."""
    if selected and selected != AUTO and selected in LANGUAGES:
        return selected
    return SCRIPT_TO_LANGUAGE.get(script, DEFAULT_LANGUAGE)


def _pick(table, language_name, **fmt):
    options = table.get(language_name) or table["English"]
    return random.choice(options).format(**fmt) if fmt else random.choice(options)


# ------------------------------------------------------------- main function
def process_message(text, settings=None, store=None, history=None, update=True):
    from modules.tasks_module import TaskStore
    settings = settings or {}
    store = store if store is not None else TaskStore()
    now = settings.get("now") or datetime.now()

    nlp = preprocess_text(text, vocabulary=get_vocabulary())
    entities = extract_entities(text, now)
    intent = detect_intent(nlp, text, entities)
    sentiment = analyze_sentiment(text)
    script = detect_script(text)
    language = reply_language_for(settings.get("language"), script)
    lang_name = LANGUAGES[language]["name"]
    auto = not settings.get("language") or settings.get("language") == AUTO
    mood = ("upset or stressed" if sentiment["label"] == "negative" and sentiment["score"] <= -0.3
            else "happy" if sentiment["score"] >= 0.6 else None)

    c = {"text": text, "nlp": nlp, "entities": entities, "now": now, "store": store,
         "update": update, "language": language, "lang_name": lang_name,
         "llm_language": None if auto else lang_name, "history": history or [],
         "candidates": llm_module.candidates(settings), "search": bool(settings.get("search")),
         "city": store.profile.get("city") or settings.get("city") or "",
         "mood": mood, "sentiment": sentiment, "fallback_note": None}
    c["ready"] = bool(c["candidates"])
    out = {"reply": None, "facts": None, "tool": None, "used_llm": False, "warning": None}

    name = intent["intent"]
    try:
        _route(name, c, out)
    except ServiceError as exc:
        out["warning"] = str(exc)
        out["tool"] = out["tool"] or (name if name in TOOL_INTENTS else None)
        if out["reply"] is None:
            out["reply"] = str(exc)
    except ValueError as exc:
        out["reply"] = str(exc)

    return {"nlp": nlp, "entities": entities, "intent": intent, "sentiment": sentiment,
            "script": script, "reply_language": language, "reply": out["reply"],
            "facts": out["facts"], "tool": out["tool"], "used_llm": out["used_llm"],
            "warning": out["warning"]}


# ------------------------------------------------------------------ AI helpers
def _ai(c, call):
    """Run call(provider, key, model) on the first AI provider that works."""
    last = None
    for provider, key, model in c["candidates"]:
        try:
            text = call(provider, key, model)
            if last is not None:
                c["fallback_note"] = f"The first AI provider failed ({last}); used {provider} instead."
            return text
        except ServiceError as exc:
            last = exc
    raise last


def _chat(c, out, facts=None):
    """Answer with the AI model. Returns True if it worked."""
    if not c["ready"]:
        return False
    profile = c["store"].profile
    try:
        out["reply"] = _ai(c, lambda p, k, m: llm_module.ask(
            c["text"], p, k, m, c["llm_language"], profile, facts=facts, history=c["history"],
            search=c["search"] and p == "gemini", mood=c["mood"]))
    except ServiceError as exc:
        out["warning"] = str(exc)
        return False
    out["used_llm"] = True
    out["warning"] = c["fallback_note"]
    return True


def _say_facts(c, out, facts, tool, polish=False):
    """Use tool facts as the reply; the AI model rewords them when it helps."""
    out["facts"], out["tool"] = facts, tool
    english = c["lang_name"] == "English"
    if c["ready"] and (polish or not english):
        try:
            if polish:
                if _chat(c, out, facts=facts):
                    return
            else:
                out["reply"] = _ai(c, lambda p, k, m: llm_module.narrate(
                    facts, p, k, m, c["lang_name"]))
                out["used_llm"] = True
                out["warning"] = c["fallback_note"]
                return
        except ServiceError as exc:
            out["warning"] = str(exc)
    out["reply"] = facts


def _ask_for(out, tool, message):
    out["reply"], out["tool"] = message, tool


# ---------------------------------------------------------------------- routing
def _route(name, c, out):
    e, store = c["entities"], c["store"]
    n = f", {store.profile['name']}" if store.profile.get("name") else ""
    lang = c["lang_name"]

    if name == "greeting":
        out["reply"] = _pick(GREETING, lang, n=n)
    elif name == "thanks":
        out["reply"] = _pick(THANKS, lang)
    elif name == "farewell":
        out["reply"] = _pick(FAREWELL, lang)
    elif name == "help":
        _say_facts(c, out, HELP_TEXT, None)
    elif name == "about_bot":
        _say_facts(c, out, ABOUT_TEXT, None)
    elif name == "how_are_you":
        if not _chat(c, out):
            out["reply"] = "I'm doing great, thanks for asking! How are you?"
    elif name == "joke":
        if not _chat(c, out):
            out["reply"] = random.choice(JOKES)
    elif name == "time_query":
        place = e.get("place")
        _say_facts(c, out, clock_module.time_in_place(place) if place
                   else clock_module.time_text(c["now"]), name)
    elif name == "date_query":
        _say_facts(c, out, clock_module.date_text(c["now"]), name)
    elif name == "weather":
        place = e.get("place") or c["city"]
        if not place:
            _ask_for(out, name, "Which city? For example, weather in Hyderabad. You can also say "
                                "'I live in' and your city, and I will remember it.")
            return
        _say_facts(c, out, weather_module.weather_report(place)["text"], name, polish=True)
    elif name == "calculate":
        calc = e["calc"]
        _say_facts(c, out, calc["error"] or f"The answer is {calc['result']}.", name)
    elif name == "convert":
        _say_facts(c, out, convert_module.conversion_text(e["convert"]), name)
    elif name == "news":
        items = news_module.headlines(e.get("news_topic"))
        _say_facts(c, out, news_module.headlines_text(items, e.get("news_topic")), name)
    elif name == "remember_profile":
        _remember(c, out)
    elif name.startswith(("timer_", "reminder_", "note_", "todo_")):
        _tasks(name, c, out)
    else:
        _general(c, out)


def _remember(c, out):
    e, store = c["entities"], c["store"]
    parts = []
    if e.get("name"):
        if c["update"]:
            store.set_profile("name", e["name"])
        parts.append(f"Nice to meet you, {e['name']}! I'll remember your name.")
    if e.get("city"):
        if c["update"]:
            store.set_profile("city", e["city"])
        parts.append(f"Got it, you live in {e['city']}. I'll use that for weather.")
    _say_facts(c, out, " ".join(parts), "remember_profile")


def _tasks(name, c, out):
    e, store, now = c["entities"], c["store"], c["now"]
    out["tool"] = name
    if name == "timer_set":
        seconds = e.get("duration")
        if not seconds:
            return _ask_for(out, name, "For how long? For example, set a timer for ten minutes.")
        if c["update"]:
            store.add_timer(seconds, now=now)
        text = f"Okay, timer set for {format_duration(seconds)}."
    elif name == "timer_show":
        timers = store.active_timers(now)
        if not timers:
            text = "You have no active timers."
        elif len(timers) == 1:
            text = f"You have {format_duration(timers[0]['remaining'])} left on your timer."
        else:
            text = "You have " + str(len(timers)) + " timers. " + ". ".join(
                f"Timer {i}: {format_duration(t['remaining'])} left" for i, t in enumerate(timers, 1)) + "."
    elif name == "timer_cancel":
        count = store.cancel_timers() if c["update"] else len(store.active_timers(now))
        text = f"Okay, I cancelled {count} timer{'s' if count != 1 else ''}." if count else "You have no active timers."
    elif name == "reminder_set":
        info = e.get("reminder")
        if not info or not info["when"]:
            return _ask_for(out, name, "When should I remind you? For example, remind me to call "
                                       "mom at 6 pm, or in 30 minutes.")
        if c["update"]:
            store.add_reminder(info["text"], info["when"])
        when = describe_when(info["when"], now)
        text = (f"Okay, alarm set for {when}." if info["text"] == "alarm"
                else f"Okay, I'll remind you to {info['text']} {when}.")
    elif name == "reminder_show":
        items = store.active_reminders()
        text = ("You have no reminders." if not items else "Your reminders: " + ". ".join(
            f"{r['text']}, {describe_when(datetime.fromisoformat(r['due']), now)}" for r in items) + ".")
    elif name == "reminder_clear":
        count = store.clear_reminders() if c["update"] else len(store.active_reminders())
        text = f"Okay, I cleared {count} reminder{'s' if count != 1 else ''}."
    elif name == "note_add":
        note = e.get("note")
        if not note:
            return _ask_for(out, name, "What should I note? For example, take a note: buy milk.")
        if c["update"]:
            store.add_note(note)
        text = f"Okay, I saved your note: {note}."
    elif name == "note_show":
        notes = store.notes()
        text = ("You have no notes." if not notes else "Your notes: " + ". ".join(
            f"{i}, {n['text']}" for i, n in enumerate(notes, 1)) + ".")
    elif name == "note_clear":
        count = store.clear_notes() if c["update"] else len(store.notes())
        text = f"Okay, I deleted {count} note{'s' if count != 1 else ''}."
    else:                                              # to-do and shopping lists
        lowered = c["text"].lower()
        list_name = (e["list_add"]["list"] if e.get("list_add") else
                     "shopping" if "shopping" in lowered or "grocery" in lowered else "to-do")
        if name == "todo_add":
            if c["update"]:
                store.add_todo(e["list_add"]["item"], list_name)
            text = f"Added {e['list_add']['item']} to your {list_name} list."
        elif name == "todo_show":
            items = store.todos(list_name)
            text = (f"Your {list_name} list is empty." if not items else
                    f"Your {list_name} list: " + ", ".join(items) + ".")
        else:
            count = store.clear_todos(list_name) if c["update"] else len(store.todos(list_name))
            text = f"Okay, I cleared your {list_name} list ({count} items)."
    _say_facts(c, out, text, name)


def _general(c, out):
    out["tool"] = "chat"
    if _chat(c, out):
        return
    e = c["entities"]
    lang_code = LANGUAGES[c["language"]]["code"]
    topic = e.get("wiki_topic")
    if topic and not out["warning"]:
        try:
            summary = wiki_module.summary(topic, lang_code)
            out["facts"], out["tool"] = summary["text"], "wikipedia"
            out["reply"] = f"According to Wikipedia: {summary['text']}"
            return
        except ServiceError as exc:
            out["warning"] = str(exc)
    if c["sentiment"]["label"] == "negative" and c["sentiment"]["score"] <= -0.3:
        out["reply"] = "I'm sorry you're feeling that way. I'm here to listen. " + OFFLINE_CHAT
    else:
        out["reply"] = OFFLINE_CHAT
