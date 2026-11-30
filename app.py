"""
app.py - Vaani: an everyday voice assistant (speak a question, hear the answer)

Run with:  streamlit run app.py

Voice in  -> speech-to-text (Google / Whisper on Groq / Gemini audio)
          -> NLP + intent -> tools (timers, weather, news...) or AI chat
Voice out -> text-to-speech (gTTS / Edge neural voices), in the language you spoke
"""

import hashlib
import os
from collections import Counter
from datetime import datetime

import pandas as pd
import streamlit as st

from modules import config, llm_module
from modules.analysis_module import word_error_rate
from modules.http_util import ServiceError
from modules.pipeline import process_message, warm_up_all
from modules.speech_module import transcribe
from modules.tasks_module import TaskStore
from modules.timeparse_module import describe_when, format_duration
from modules.tts_module import synthesize

MAX_INPUT_CHARS = 1500
SUGGESTIONS = [("⏰ 5 minute timer", "set a timer for 5 minutes"), ("🌦️ Weather", "what's the weather"),
               ("📰 News", "what's the latest news"), ("😄 Joke", "tell me a joke"),
               ("🧮 Maths", "what is 15 percent of 240"), ("💱 Money", "convert 100 dollars to rupees"),
               ("🕒 Tokyo time", "what time is it in Tokyo"), ("📝 Note", "take a note buy milk")]
TOOL_ICONS = {"weather": "🌦️ weather", "news": "📰 news", "time_query": "🕒 clock", "date_query": "📅 calendar",
              "calculate": "🧮 calculator", "convert": "💱 converter", "wikipedia": "📖 Wikipedia",
              "chat": "💬 chat", "remember_profile": "🧠 memory"}
SENTIMENT_ICONS = {"positive": "😊", "neutral": "😐", "negative": "😞"}
STT_LABELS = {"google": "Google (free, you choose the language)",
              "groq": "Whisper on Groq (free key, detects language)",
              "gemini": "Gemini audio (free key, detects language)"}

st.set_page_config(page_title="Vaani - Voice Assistant", page_icon="🎙️", layout="wide")


@st.cache_resource(show_spinner="Loading NLP resources (first run only)...")
def load_resources():
    warm_up_all()
    return True


@st.cache_resource
def get_store():
    return TaskStore(config.DATA_DIR / "assistant_data.json")


def init_state():
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("llm_history", [])
    st.session_state.setdefault("last_audio_hash", None)
    st.session_state.setdefault("pending", None)


# ---------------------------------------------------------------- sidebar
def model_box(provider, api_key):
    default = config.PROVIDERS[provider]["model"]
    if st.button("🔄 List available models", key=f"lm_{provider}") and api_key:
        try:
            st.session_state[f"models_{provider}"] = llm_module.list_models(provider, api_key)
        except ServiceError as exc:
            st.error(str(exc))
    models = st.session_state.get(f"models_{provider}")
    if models:
        return st.selectbox("Model", models, index=models.index(default) if default in models else 0,
                            key=f"modelsel_{provider}")
    return st.text_input("Model name", value=default, key=f"model_{provider}")


def render_sidebar():
    with st.sidebar:
        st.header("⚙️ Settings")
        language = st.selectbox("Language", [config.AUTO] + list(config.LANGUAGES))
        stt_engine = st.radio("Speech recognition", list(STT_LABELS), format_func=STT_LABELS.get)
        if stt_engine == "google" and language == config.AUTO:
            st.caption("Google needs a language: Auto uses English (India). Pick one, or use Whisper / Gemini.")
        speak = st.checkbox("🔊 Speak the answers", value=True)
        voice_engine = st.radio("Voice", ["gtts", "edge"], horizontal=True,
                                format_func=lambda e: {"gtts": "Google", "edge": "Edge neural"}[e])
        gender = st.radio("Voice style (Edge)", ["female", "male"], horizontal=True)
        speed = st.slider("Speaking speed", 0.7, 1.3, 1.0, 0.05)
        city = st.text_input("Home city (for weather)", placeholder="e.g. Hyderabad")

        st.subheader("🤖 AI model (free providers)")
        visible = [p for p, v in config.PROVIDERS.items()
                   if p == "none" or v.get("free") or os.environ.get("SHOW_PAID_PROVIDERS")]

        def key_for(name):
            info = config.PROVIDERS[name]
            typed = st.text_input(f"{info['label']} key ({info['env']})", type="password",
                                  key=f"key_{name}", help=f"Get it at {info.get('signup', '')}")
            return typed.strip() or config.env_value(info["env"])

        default = next((i for i, p in enumerate(visible)
                        if p != "none" and config.env_value(config.PROVIDERS[p]["env"])), 0)
        provider = st.selectbox("Main provider", visible, index=default,
                                format_func=lambda p: config.PROVIDERS[p]["label"])
        api_key, model, backups = "", "", []
        if provider != "none":
            api_key = key_for(provider)
            st.caption("✅ key found" if api_key else
                       f"⚠️ no key yet. Free key: {config.PROVIDERS[provider].get('signup', '')}")
            model = model_box(provider, api_key)
        with st.expander("Backup providers (used automatically if the main one hits its free limit)"):
            for name in [p for p in visible if p not in ("none", provider)]:
                key = key_for(name)
                if key:
                    backups.append({"provider": name, "api_key": key, "model": ""})
            st.caption(f"{len(backups)} backup provider(s) ready")
        search = st.checkbox("🌐 Use Google Search for fresh facts (Gemini)", value=False)

        show_details = st.checkbox("Show NLP details in chat", value=False)
        if st.button("🗑️ Clear conversation"):
            st.session_state.history, st.session_state.llm_history = [], []
            st.rerun()
        if st.session_state.history:
            st.download_button("⬇️ Download chat (.txt)", history_as_text(), file_name="vaani_chat.txt")

    settings = {"language": language, "stt_engine": stt_engine, "speak": speak,
                "voice_engine": voice_engine, "gender": gender, "speed": speed, "city": city.strip(),
                "provider": provider, "api_key": api_key, "model": model, "backups": backups,
                "search": search, "show_details": show_details}
    keys = {p: k for p, k, _m in llm_module.candidates(settings)}
    settings["stt_keys"] = {"groq": keys.get("groq"),
                            "gemini": (keys["gemini"], None) if keys.get("gemini") else None}
    return settings


def history_as_text():
    return "\n".join(f"[{h['time']}] You ({h['source']}): {h['user']}\n[{h['time']}] Vaani: "
                     f"{h['result']['reply']}\n" for h in st.session_state.history)


# ------------------------------------------------------------- chat logic
def play(audio, mime, autoplay=False):
    try:
        st.audio(audio, format=mime, autoplay=autoplay)
    except TypeError:                         # older Streamlit without autoplay
        st.audio(audio, format=mime)


def speak_text(text, language, settings):
    return synthesize(text, language, settings["voice_engine"], settings["gender"], settings["speed"])


def handle_message(text, source, settings):
    text = (text or "").strip()[:MAX_INPUT_CHARS]
    if not text:
        st.warning("Empty message ignored.")
        return
    with st.spinner("Thinking..."):
        try:
            result = process_message(text, settings, get_store(), st.session_state.llm_history)
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")
            return
    audio, mime, audio_error = None, "audio/mpeg", None
    if settings["speak"]:
        with st.spinner("Speaking..."):
            audio, mime, audio_error = speak_text(result["reply"], result["reply_language"], settings)
    st.session_state.llm_history.append((text, result["reply"]))
    st.session_state.history.append({"time": datetime.now().strftime("%I:%M:%S %p"), "source": source,
                                     "user": text, "result": result, "audio": audio, "mime": mime,
                                     "audio_error": audio_error, "autoplay": audio is not None})


def render_nlp_details(result):
    nlp, intent = result["nlp"], result["intent"]
    st.write("**Script:**", result["script"], "| **Reply language:**", result["reply_language"])
    st.write("**Cleaned:**", nlp["cleaned"] or "-", "| **Tokens:**", nlp["tokens"])
    if nlp["corrections"]:
        st.write("**Spelling fixes:**", ", ".join(f"{a} → {b}" for a, b in nlp["corrections"]))
    if nlp["tokens"]:
        tags = dict(enumerate(nlp["pos_tags"]))
        st.dataframe(pd.DataFrame([{"token": t, "stem": nlp["stems"][i], "lemma": nlp["lemmas"][i],
                                    "POS": tags[i][1] if i in tags else "-"}
                                   for i, t in enumerate(nlp["tokens"])]), hide_index=True)
    st.write("**Sentence type:**", nlp["sentence_type"], "| **Negations:**", nlp["negations"] or "none")
    st.write("**Entities:**", {k: str(v) for k, v in result["entities"].items()} or "none")
    st.write("**Intent:**", intent["intent"], f"| confidence {intent['confidence']:.0%} | "
             f"matched {intent['matched']}")
    st.write("**Sentiment:**", result["sentiment"]["label"], result["sentiment"]["score"])


def render_chat(settings):
    if not st.session_state.history:
        st.info("Tap the microphone and talk, or type. Try: *set a timer for 10 minutes*, "
                "*what's the weather in Tokyo*, *remind me to call mom at 6 pm*, "
                "*what is 15 percent of 240*, or just ask anything.")
    for item in st.session_state.history:
        r = item["result"]
        with st.chat_message("user"):
            st.write(("🎙️ " if item["source"] == "voice" else "⌨️ ") + item["user"])
            st.caption(item["time"])
        with st.chat_message("assistant"):
            st.markdown(r["reply"])
            tool = TOOL_ICONS.get(r["tool"] or "", "🛠️ " + r["tool"] if r["tool"] else "💬 chat")
            st.caption(f"{tool} · {'🤖 AI' if r['used_llm'] else 'no AI'} · {r['reply_language']} · "
                       f"{SENTIMENT_ICONS[r['sentiment']['label']]}")
            if r["warning"]:
                st.warning(r["warning"])
            if item["audio"]:
                play(item["audio"], item["mime"], item.pop("autoplay", False))
            elif item["audio_error"]:
                st.caption("🔇 " + item["audio_error"])
            if settings["show_details"]:
                with st.expander("NLP details"):
                    render_nlp_details(r)


# -------------------------------------------- timers and reminders (live)
def _alerts_body(settings):
    """Announce finished timers/reminders (spoken) and show countdowns."""
    store, now = get_store(), datetime.now()
    for kind, text in store.collect_due(now):
        message = f"Your {text} timer is done." if kind == "timer" else f"Reminder: {text}."
        st.success(("⏰ " if kind == "timer" else "🔔 ") + message)
        if settings["speak"]:
            language = settings["language"] if settings["language"] in config.LANGUAGES else config.DEFAULT_LANGUAGE
            found = llm_module.candidates(settings)
            if found and config.LANGUAGES[language]["name"] != "English":
                try:
                    message = llm_module.narrate(message, *found[0], language=config.LANGUAGES[language]["name"])
                except ServiceError:
                    language = config.DEFAULT_LANGUAGE
            audio, mime, _err = speak_text(message, language, settings)
            if audio:
                play(audio, mime, autoplay=True)
    for t in store.active_timers(now):
        done = min(1.0, max(0.0, 1 - t["remaining"] / max(t["seconds"], 1)))
        st.progress(done, text=f"⏳ {t['label'] or format_duration(t['seconds'])} timer: "
                               f"{format_duration(t['remaining'])} left")


try:
    alerts_panel = st.fragment(run_every=1)(_alerts_body)     # refreshes every second
except Exception:
    alerts_panel = _alerts_body


# ------------------------------------------------------------------- tabs
def tab_tasks():
    store, now = get_store(), datetime.now()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("⏰ Reminders and alarms")
        items = store.active_reminders()
        for r in items:
            st.write(f"🔔 **{r['text']}**, {describe_when(datetime.fromisoformat(r['due']), now)}")
        if not items:
            st.caption("No reminders. Say: remind me to call mom at 6 pm")
        if items and st.button("Clear reminders"):
            store.clear_reminders()
            st.rerun()
    with c2:
        st.subheader("📝 Notes")
        for i, note in enumerate(store.notes(), 1):
            st.write(f"{i}. {note['text']}")
        if not store.notes():
            st.caption("No notes. Say: take a note buy milk")
        new_note = st.text_input("Add a note", key="new_note")
        if new_note.strip() and st.button("Save note"):
            store.add_note(new_note.strip())
            st.rerun()
    with c3:
        st.subheader("✅ Lists")
        for name in ("to-do", "shopping"):
            st.write(f"**{name.title()}**")
            for item in store.todos(name):
                st.write("• " + item)
            if not store.todos(name):
                st.caption("Empty. Say: add milk to my shopping list")
        if st.button("Clear both lists"):
            store.clear_todos("to-do")
            store.clear_todos("shopping")
            st.rerun()
    st.divider()
    st.write("**Profile Vaani remembers:**", store.profile or "nothing yet. Say: my name is ...")


def tab_look(settings):
    st.write("Show Vaani a photo and ask about it (a vision model reads it). Needs a free **Gemini** key.")
    vision = llm_module.pick_vision(llm_module.candidates(settings))
    if not vision:
        st.info("Add a free Gemini key (aistudio.google.com/apikey) in the sidebar.")
    photo = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])
    if st.checkbox("Use the camera instead"):
        photo = st.camera_input("Take a photo") or photo
    question = st.text_input("Your question", value="What is in this photo?")
    if photo is not None:
        st.image(photo, width=320)
        if st.button("👁️ Ask") and vision:
            provider, key, model = vision
            language = None if settings["language"] == config.AUTO else config.LANGUAGES[settings["language"]]["name"]
            try:
                with st.spinner("Looking..."):
                    answer = llm_module.describe_image(photo.getvalue(), photo.type or "image/jpeg", question,
                                                       provider, key, model, language, get_store().profile)
            except ServiceError as exc:
                st.error(str(exc))
                return
            st.success(answer)
            if settings["speak"]:
                audio, mime, _err = speak_text(answer, settings["language"] if settings["language"]
                                               in config.LANGUAGES else config.DEFAULT_LANGUAGE, settings)
                if audio:
                    play(audio, mime)


def tab_analytics():
    history = st.session_state.history
    if not history:
        st.info("Talk to Vaani first, then come back for analytics.")
        return
    results = [h["result"] for h in history]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Messages", len(history))
    c2.metric("By voice", sum(h["source"] == "voice" for h in history))
    c3.metric("Answered by AI", sum(r["used_llm"] for r in results))
    c4.metric("Avg confidence", f"{sum(r['intent']['confidence'] for r in results) / len(results):.0%}")
    st.write("**Intents**")
    st.bar_chart(pd.Series(Counter(r["intent"]["intent"] for r in results)))
    st.write("**Reply languages**")
    st.bar_chart(pd.Series(Counter(r["reply_language"] for r in results)))
    st.write("**Sentiment**")
    st.bar_chart(pd.Series(Counter(r["sentiment"]["label"] for r in results)))


def tab_lab(settings):
    sub = st.tabs(["🔬 Pipeline", "🎯 Speech accuracy (WER)"])
    with sub[0]:
        sentence = st.text_input("Sentence", value="Remind me to call mom at 6 pm tomorrow", key="lab_s")
        if sentence.strip():
            result = process_message(sentence, {**settings, "provider": "none", "backups": []},
                                     TaskStore(), [], update=False)
            render_nlp_details(result)
            st.success("Offline answer: " + result["reply"])
    with sub[1]:
        st.write("**Word Error Rate (WER)** measures speech-to-text accuracy. Speak a sentence, then "
                 "type what you really said.")
        voice = [h for h in st.session_state.history if h["source"] == "voice"]
        heard = st.text_input("What was recognised", value=voice[-1]["user"] if voice else "",
                              key=f"wer_h_{len(voice)}")
        said = st.text_input("What you actually said", key="wer_s")
        if heard.strip() and said.strip():
            res = word_error_rate(said, heard)
            m1, m2, m3 = st.columns(3)
            m1.metric("WER", f"{res['wer']:.0%}")
            m2.metric("Word accuracy", f"{res['accuracy']:.0%}")
            m3.metric("Errors / words", f"{res['errors']} / {res['reference_words']}")


# ------------------------------------------------------------------- main
def main():
    init_state()
    load_resources()
    settings = render_sidebar()

    st.title("🎙️ Vaani")
    st.caption("Your voice assistant: ask by voice, hear the answer. Timers, reminders, weather, news, "
               "maths, translations and anything you want to chat about.")
    alerts_panel(settings)

    columns = st.columns(len(SUGGESTIONS))
    for column, (label, text) in zip(columns, SUGGESTIONS):
        if column.button(label, key=f"chip_{label}"):
            st.session_state.pending = text

    audio = st.audio_input("🎙️ Tap the mic, speak, then tap stop")
    if audio is not None:
        data = audio.getvalue()
        digest = hashlib.md5(data).hexdigest()
        if digest != st.session_state.last_audio_hash:
            st.session_state.last_audio_hash = digest
            language = None if settings["language"] == config.AUTO else settings["language"]
            with st.spinner("Listening..."):
                heard = transcribe(data, settings["stt_engine"], language, settings["stt_keys"])
            if heard["notice"]:
                st.info(heard["notice"])
            if heard["error"]:
                st.error(heard["error"])
            else:
                st.success(f"I heard: “{heard['text']}”")
                handle_message(heard["text"], "voice", settings)

    typed = st.chat_input("...or type here")
    if typed:
        handle_message(typed, "text", settings)
    if st.session_state.pending:
        text, st.session_state.pending = st.session_state.pending, None
        handle_message(text, "text", settings)

    tabs = st.tabs(["💬 Chat", "✅ Tasks", "👁️ Look", "📊 Analytics", "🧪 NLP lab"])
    with tabs[0]:
        render_chat(settings)
    with tabs[1]:
        tab_tasks()
    with tabs[2]:
        tab_look(settings)
    with tabs[3]:
        tab_analytics()
    with tabs[4]:
        tab_lab(settings)


main()
