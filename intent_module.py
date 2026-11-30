"""
intent_module.py
----------------
Rule-based intent detection for everyday voice commands.

Scoring: phrase = 2 points, keyword (after stemming) = 1 point, a word in the
user's own language = 2 points. Highest score wins; ties go to the intent listed
first (so "clear my notes" beats "my notes"). confidence = best / sum of scores.

Order of checks:
  1. entities: a calculation, a conversion, "add X to my list", "my name is X"
  2. rule scoring (+ native-language words)
  3. cosine-similarity fallback (similarity_module)
  4. everything else -> general_chat (answered by the AI model, or Wikipedia offline)
"""

from modules.nlp_module import stem_word
from modules.similarity_module import best_similar_intent

INTENT_RULES = {
    "greeting": {"keywords": ["hello", "hi", "hey", "namaste", "namaskaram", "vanakkam", "hola"],
                 "phrases": ["good morning", "good afternoon", "good evening"]},
    "farewell": {"keywords": ["bye", "goodbye"], "phrases": ["see you", "good night", "take care"]},
    "thanks": {"keywords": ["thanks", "thank", "thankyou", "dhanyavad", "dhanyavadalu"], "phrases": []},
    "how_are_you": {"keywords": [], "phrases": ["how are you", "hows it going", "whats up", "how do you do"]},
    "help": {"keywords": ["help"], "phrases": ["what can you do", "how to use", "what can i ask"]},
    "about_bot": {"keywords": [], "phrases": ["who are you", "your name", "what are you",
                                              "who made you", "who created you", "introduce yourself"]},
    "timer_cancel": {"keywords": [], "phrases": ["cancel timer", "cancel the timer", "cancel my timer",
                                                 "stop the timer", "stop timer", "cancel all timers",
                                                 "delete the timer", "delete timer"]},
    "timer_show": {"keywords": [], "phrases": ["how much time is left", "time left", "how long is left",
                                               "show my timers", "check my timer", "check timer",
                                               "my timers", "timer status"]},
    "timer_set": {"keywords": ["timer"], "phrases": ["set a timer", "start a timer", "timer for",
                                                     "set timer", "countdown for", "start a countdown"]},
    "reminder_clear": {"keywords": [], "phrases": ["clear reminders", "clear my reminders",
                                                   "delete reminders", "delete my reminders",
                                                   "cancel reminders", "cancel all reminders",
                                                   "cancel my alarm", "cancel the alarm"]},
    "reminder_show": {"keywords": [], "phrases": ["my reminders", "show reminders", "list reminders",
                                                  "what are my reminders", "my alarms",
                                                  "show my alarms", "any reminders"]},
    "reminder_set": {"keywords": [], "phrases": ["remind me", "set a reminder", "set an alarm",
                                                 "set alarm", "wake me up", "alarm for", "alarm at"]},
    "note_clear": {"keywords": [], "phrases": ["clear notes", "clear my notes", "delete notes",
                                               "delete my notes", "delete all notes"]},
    "note_show": {"keywords": [], "phrases": ["my notes", "show notes", "show my notes", "read my notes",
                                              "what are my notes", "what did i note", "read notes"]},
    "note_add": {"keywords": [], "phrases": ["take a note", "make a note", "note down", "note that",
                                             "write down", "save a note", "jot down", "remember that"]},
    "todo_clear": {"keywords": [], "phrases": ["clear my list", "clear my to do list", "clear my todo list",
                                               "clear my shopping list", "clear the list", "delete my list",
                                               "empty my list"]},
    "todo_show": {"keywords": [], "phrases": ["my to do list", "my todo list", "my shopping list",
                                              "my grocery list", "show my list", "read my list",
                                              "whats on my list", "what is on my list", "my tasks",
                                              "show my tasks", "read my to do", "show my to do"]},
    "todo_add": {"keywords": [], "phrases": ["add to my list", "add to my to do list",
                                             "add to my shopping list", "add to the list"]},
    "time_query": {"keywords": [], "phrases": ["what time", "the time", "current time", "time is it",
                                               "time now", "time in", "time at"]},
    "date_query": {"keywords": [], "phrases": ["what date", "the date", "todays date", "what day",
                                               "which day", "date today", "date is it"]},
    "weather": {"keywords": ["weather", "forecast", "umbrella"],
                "phrases": ["will it rain", "is it raining", "is it going to rain", "how hot",
                            "how cold", "is it hot", "is it cold", "chance of rain",
                            "temperature in", "temperature today", "temperature outside"]},
    "news": {"keywords": ["news", "headlines"],
             "phrases": ["whats happening", "latest news", "top stories", "whats going on in the world"]},
    "joke": {"keywords": ["joke", "funny"], "phrases": ["make me laugh", "tell me something funny"]},
}

NATIVE_HINTS = {
    "weather": ["వాతావరణం", "मौसम", "வானிலை", "ಹವಾಮಾನ", "हवामान", "കാലാവസ്ഥ", "હવામાન", "আবহাওয়া"],
    "news": ["వార్తలు", "समाचार", "खबर", "செய்திகள்", "ಸುದ್ದಿ", "बातम्या", "വാർത്ത", "સમાચાર", "খবর"],
    "date_query": ["తేదీ", "तारीख", "தேதி", "ದಿನಾಂಕ"],
}


def get_rule_vocabulary():
    words = set()
    for rules in INTENT_RULES.values():
        words.update(rules["keywords"])
        for phrase in rules["phrases"]:
            words.update(phrase.split())
    return words


def _result(intent, score, confidence, matched):
    return {"intent": intent, "score": score, "confidence": confidence, "matched": matched}


def detect_intent(nlp_result, text="", entities=None):
    entities = entities or {}
    if entities.get("calc"):
        return _result("calculate", 3, 1.0, ["maths expression"])
    if entities.get("convert"):
        return _result("convert", 3, 1.0, ["unit or currency conversion"])
    if entities.get("list_add"):
        return _result("todo_add", 3, 1.0, ["add X to my list"])
    if entities.get("name") or entities.get("city"):
        return _result("remember_profile", 3, 1.0, ["my name / where I live"])

    padded = f" {nlp_result['cleaned']} "
    stems = set(nlp_result["stems"])
    lowered = (text or "").lower()
    order = list(INTENT_RULES)
    scores, matches = {}, {}
    for intent, rules in INTENT_RULES.items():
        score, found = 0, []
        for phrase in rules["phrases"]:
            if f" {phrase} " in padded:
                score += 2
                found.append(phrase)
        for keyword in rules["keywords"]:
            if stem_word(keyword) in stems:
                score += 1
                found.append(keyword)
        for hint in NATIVE_HINTS.get(intent, []):
            if hint in lowered:
                score += 2
                found.append(hint)
        if score:
            scores[intent], matches[intent] = score, found

    if scores:
        total = sum(scores.values())
        best = max(scores, key=lambda i: (scores[i], -order.index(i)))
        return _result(best, scores[best], round(scores[best] / total, 2), matches[best])

    similar = best_similar_intent(nlp_result["filtered_tokens"])
    if similar:
        intent, cosine_score, example = similar
        return _result(intent, 1, round(cosine_score, 2), [f'similar to "{example}"'])
    return _result("general_chat", 0, 0.0, [])
