"""
llm_module.py
-------------
Talks to an AI model through its web API (needs a FREE API key).
Free providers: Google Gemini, Groq, OpenRouter. Paid and optional: OpenAI,
Anthropic Claude. Groq and OpenRouter speak the same "OpenAI format".

Jobs:
  ask()              chat like Gemini / Siri, with memory, facts and optional
                     Google Search grounding (Gemini)
  narrate()          say tool results in the user's language
  describe_image()   answer a question about a photo (vision, Gemini)
  transcribe_gemini() speech to text with Gemini audio understanding

Requests are built by small pure functions (request_spec / parse_response) so
they can be tested without internet. No SDK needed, only `requests`.
"""

import base64
from datetime import datetime

from modules.config import GEMINI_FALLBACK_MODELS, PROVIDERS
from modules.http_util import ServiceError, get_json, post_json

SYSTEM_PROMPT = """You are Vaani, a friendly and smart voice assistant, like Siri and Gemini. The user speaks to you and hears your answer, so you must sound natural when read aloud.

Style:
- {language_rule}
- Keep answers short: usually 1 to 4 sentences. Give more detail only when the user asks for it.
- Speak naturally. No markdown, bullet symbols, emojis, tables, web links or code blocks. Say numbers and units the way people speak.
- Be warm, helpful and a little witty when it fits. Do not lecture.
- Ask one short follow-up question only when you really need more information.

Rules:
- Use the numbers and facts given under FACTS exactly. Never invent weather, times, prices or news. If you do not know something, or it may have changed, say so.
- You cannot make phone calls, send messages, play music or control devices. You CAN set timers, alarms, reminders, notes and to-do lists, check weather, time, news and Wikipedia, convert units and currency, and do maths. If asked for something you cannot do, say so kindly and offer what you can do.
- For medical, legal and money questions give general information and suggest a qualified professional.
- Politely refuse harmful or illegal requests.
- If the user seems upset or stressed, answer with empathy first.

Context: today is {now}. The user's name: {name}. The user's home city: {city}.{mood}"""


def build_system_prompt(language=None, profile=None, now=None, mood=None):
    profile = profile or {}
    now = now or datetime.now()
    rule = (f"Reply in {language}." if language else
            "Reply in the same language the user speaks, and in the same style "
            "(for example, if they write Telugu in English letters, do the same).")
    return SYSTEM_PROMPT.format(
        language_rule=rule, now=f"{now:%A, %d %B %Y, %I:%M %p}".replace(" 0", " "),
        name=profile.get("name") or "not known", city=profile.get("city") or "not known",
        mood=f" The user seems {mood}." if mood else "")


# ------------------------------------------------------------- message blocks
def text_block(text):
    return {"type": "text", "text": text}


def image_block(data, mime="image/jpeg"):
    return {"type": "image", "mime": mime, "b64": base64.b64encode(data).decode("ascii")}


def audio_block(data, mime="audio/wav"):
    return {"type": "audio", "mime": mime, "b64": base64.b64encode(data).decode("ascii")}


def _blocks(content):
    return [text_block(content)] if isinstance(content, str) else content


def _no_audio(block):
    if block["type"] == "audio":
        raise ValueError("Audio input is only supported with Gemini.")


def _anthropic_turn(turn):
    out = []
    for b in _blocks(turn["content"]):
        _no_audio(b)
        if b["type"] == "text":
            out.append({"type": "text", "text": b["text"]})
        else:
            out.append({"type": "image", "source": {
                "type": "base64", "media_type": b["mime"], "data": b["b64"]}})
    return {"role": turn["role"], "content": out}


# provider -> (chat URL, name of the "maximum tokens" field)
OPENAI_FORMAT = {
    "openai": ("https://api.openai.com/v1/chat/completions", "max_completion_tokens"),
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "max_tokens"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "max_tokens"),
}


def _openai_turn(turn):
    blocks = _blocks(turn["content"])
    for b in blocks:
        _no_audio(b)
    if all(b["type"] == "text" for b in blocks):
        return {"role": turn["role"], "content": " ".join(b["text"] for b in blocks)}
    out = []
    for b in blocks:
        if b["type"] == "text":
            out.append({"type": "text", "text": b["text"]})
        else:
            out.append({"type": "image_url", "image_url": {
                "url": f"data:{b['mime']};base64,{b['b64']}"}})
    return {"role": turn["role"], "content": out}


def _gemini_turn(turn):
    parts = []
    for b in _blocks(turn["content"]):
        if b["type"] == "text":
            parts.append({"text": b["text"]})
        else:                                   # image or audio
            parts.append({"inline_data": {"mime_type": b["mime"], "data": b["b64"]}})
    return {"role": "user" if turn["role"] == "user" else "model", "parts": parts}


def request_spec(provider, model, api_key, system, turns, max_tokens=800, search=False):
    """Return (url, headers, payload) for the provider's HTTP API."""
    if provider == "anthropic":
        return ("https://api.anthropic.com/v1/messages",
                {"x-api-key": api_key, "anthropic-version": "2023-06-01",
                 "content-type": "application/json"},
                {"model": model, "max_tokens": max_tokens, "system": system,
                 "messages": [_anthropic_turn(t) for t in turns]})
    if provider in OPENAI_FORMAT:
        url, token_field = OPENAI_FORMAT[provider]
        return (url, {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                {"model": model, token_field: max_tokens,
                 "messages": [{"role": "system", "content": system}]
                 + [_openai_turn(t) for t in turns]})
    if provider == "gemini":
        payload = {"system_instruction": {"parts": [{"text": system}]},
                   "contents": [_gemini_turn(t) for t in turns],
                   # extra room: some Gemini models spend tokens on thinking first
                   "generationConfig": {"maxOutputTokens": max_tokens + 1000}}
        if search:                              # Google Search grounding
            payload["tools"] = [{"google_search": {}}]
        return (f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                {"x-goog-api-key": api_key, "Content-Type": "application/json"}, payload)
    raise ValueError(f"Unknown AI provider: {provider}")


def parse_response(provider, data):
    """Extract the answer text from the provider's JSON."""
    text = ""
    try:
        if provider == "anthropic":
            text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        elif provider in OPENAI_FORMAT:
            text = data["choices"][0]["message"]["content"] or ""
        elif provider == "gemini":
            text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
    except (KeyError, IndexError, TypeError):
        text = ""
    text = text.strip()
    if not text:
        raise ServiceError("The AI model returned an empty answer. Please try again "
                           "or choose another model.")
    return text


# ---------------------------------------------------------- providers in use
def is_ready(provider, api_key):
    return provider in PROVIDERS and provider != "none" and bool(api_key)


def candidates(settings):
    """Providers to try, in order: the main one, then the backups.
    Returns [(provider, api_key, model), ...] for providers that have a key."""
    found = []
    main = settings.get("provider", "none")
    if is_ready(main, settings.get("api_key", "")):
        found.append((main, settings["api_key"], settings.get("model") or None))
    for backup in settings.get("backups") or []:
        name = backup.get("provider")
        if is_ready(name, backup.get("api_key", "")) and name not in [c[0] for c in found]:
            found.append((name, backup["api_key"], backup.get("model") or None))
    return found


def pick_vision(found):
    """First candidate whose provider can look at images."""
    return next((c for c in found if PROVIDERS[c[0]].get("vision")), None)


def pick_gemini(found):
    return next((c for c in found if c[0] == "gemini"), None)


def _models_to_try(provider, model):
    model = model or PROVIDERS[provider]["model"]
    if provider != "gemini":
        return [model]
    return [model] + [m for m in GEMINI_FALLBACK_MODELS if m != model]


def complete(provider, api_key, model, system, turns, max_tokens=800, search=False):
    """Call the provider. Gemini: try another model if one is not found (404) or its
    free quota is finished (429); if Google Search is refused (400), retry without it."""
    last = None
    for name in _models_to_try(provider, model):
        for use_search in ([True, False] if search and provider == "gemini" else [False]):
            url, headers, payload = request_spec(provider, name, api_key, system, turns,
                                                 max_tokens, use_search)
            try:
                return parse_response(provider, post_json(url, payload, headers=headers))
            except ServiceError as exc:
                last = exc
                if use_search and exc.status == 400:
                    continue
                if provider != "gemini" or exc.status not in (404, 429):
                    raise
                break
    raise last


def list_models(provider, api_key):
    """Model names the key can use (so you never depend on an outdated name)."""
    skip = ("image", "tts", "embed", "live", "audio", "robotics", "computer",
            "whisper", "guard", "orpheus")
    if provider == "gemini":
        data = get_json("https://generativelanguage.googleapis.com/v1beta/models",
                        {"pageSize": 200}, headers={"x-goog-api-key": api_key})
        names = [m["name"].replace("models/", "") for m in data.get("models", [])
                 if "generateContent" in m.get("supportedGenerationMethods", [])]
        names = [n for n in names if n.startswith(("gemini", "gemma"))
                 and not any(x in n for x in skip)]
        return sorted(names, key=lambda n: ("flash" not in n, n))
    if provider == "groq":
        data = get_json("https://api.groq.com/openai/v1/models",
                        headers={"Authorization": f"Bearer {api_key}"})
        return sorted(m["id"] for m in data.get("data", []) if not any(x in m["id"] for x in skip))
    if provider == "openrouter":
        data = get_json("https://openrouter.ai/api/v1/models")
        return sorted(m["id"] for m in data.get("data", [])
                      if str(m.get("pricing", {}).get("prompt")) in ("0", "0.0")
                      and str(m.get("pricing", {}).get("completion")) in ("0", "0.0"))
    return []


# ----------------------------------------------------------------- the jobs
def history_turns(history, limit=8):
    """history: [(question, answer), ...] -> alternating user/assistant turns."""
    turns = []
    for question, answer in history[-limit:]:
        turns.append({"role": "user", "content": question})
        turns.append({"role": "assistant", "content": answer})
    return turns


def ask(question, provider, api_key, model=None, language=None, profile=None,
        facts=None, history=None, search=False, mood=None):
    text = (f"FACTS (verified data, use these exactly):\n{facts}\n\n" if facts else "") \
        + f"User says: {question}"
    turns = history_turns(history or []) + [{"role": "user", "content": text}]
    return complete(provider, api_key, model,
                    build_system_prompt(language, profile, mood=mood), turns,
                    max_tokens=600, search=search)


def narrate(facts_text, provider, api_key, model=None, language="English"):
    """Say the same information in the user's language, in a natural spoken way."""
    system = (f"You rewrite information in {language} in a natural spoken style for a "
              "voice assistant. Keep every number and unit exact. Do not add facts. "
              "No markdown, no emojis. At most 120 words.")
    return complete(provider, api_key, model, system,
                    [{"role": "user", "content": facts_text}], max_tokens=600)


def describe_image(image_bytes, mime, question, provider, api_key, model=None,
                   language=None, profile=None):
    prompt = (question or "Describe what you see.") + \
        " Answer briefly, in a natural spoken style."
    turns = [{"role": "user", "content": [image_block(image_bytes, mime), text_block(prompt)]}]
    return complete(provider, api_key, model, build_system_prompt(language, profile),
                    turns, max_tokens=700)


def transcribe_gemini(audio_bytes, api_key, model=None, mime="audio/wav"):
    """Speech to text with Gemini (understands many languages, no language needed)."""
    system = "You are a precise speech-to-text engine."
    prompt = ("Transcribe this audio exactly as spoken, keeping the original language and "
              "script. Output only the transcript and nothing else.")
    turns = [{"role": "user", "content": [audio_block(audio_bytes, mime), text_block(prompt)]}]
    return complete("gemini", api_key, model, system, turns, max_tokens=400).strip(' "\n')
