import unittest
from datetime import datetime
from unittest import mock

import helpers
from modules.config import AUTO
from modules.http_util import ServiceError
from modules.pipeline import (JOKES, OFFLINE_CHAT, process_message, reply_language_for)
from modules.tasks_module import TaskStore

NOW = datetime(2026, 11, 17, 14, 0)
GEMINI = {"provider": "gemini", "api_key": "KEY"}


def run(text, settings=None, store=None, history=None, update=True):
    store = store if store is not None else TaskStore()
    return process_message(text, {"now": NOW, **(settings or {})}, store, history, update)


def say(text, **kw):
    return run(text, **kw)["reply"]


class TestIntents(unittest.TestCase):
    CASES = {
        "hello": "greeting", "thank you": "thanks", "bye": "farewell", "how are you": "how_are_you",
        "what can you do": "help", "who are you": "about_bot", "what time is it": "time_query",
        "what is the date today": "date_query", "what's the weather": "weather",
        "will it rain tomorrow": "weather", "do I need an umbrella": "weather",
        "latest news": "news", "tell me a joke": "joke", "what is 12 times 7": "calculate",
        "convert 5 acres to hectares": "convert", "100 dollars in rupees": "convert",
        "set a timer for 10 minutes": "timer_set", "how much time is left on my timer": "timer_show",
        "cancel my timer": "timer_cancel", "remind me to call mom at 6 pm": "reminder_set",
        "set an alarm for 6 am": "reminder_set", "show my reminders": "reminder_show",
        "clear my reminders": "reminder_clear", "take a note buy milk": "note_add",
        "what are my notes": "note_show", "clear my notes": "note_clear",
        "add milk to my shopping list": "todo_add", "what's on my shopping list": "todo_show",
        "clear my shopping list": "todo_clear", "my name is Rahul": "remember_profile",
        "I live in Pune": "remember_profile", "write me a poem about the rain": "general_chat",
        "who is Sundar Pichai": "general_chat", "హలో వాతావరణం ఎలా ఉంది": "weather",
        "howdy": "greeting", "catch you later": "farewell", "is it going to be sunny": "weather",
    }

    def test_intents(self):
        for text, expected in self.CASES.items():
            with self.subTest(text=text):
                self.assertEqual(run(text)["intent"]["intent"], expected)

    def test_call_me_later_is_not_a_name(self):
        self.assertNotEqual(run("call me later")["intent"]["intent"], "remember_profile")


class TestOfflineTools(unittest.TestCase):
    def test_name_is_remembered_and_used(self):
        store = TaskStore()
        self.assertIn("Nice to meet you, Rahul", say("my name is Rahul", store=store))
        self.assertEqual(store.profile["name"], "Rahul")
        self.assertIn("Rahul", say("hello", store=store))

    def test_time_date_and_maths(self):
        self.assertEqual(say("what time is it"), "It is 2:00 PM.")
        self.assertEqual(say("what is the date today"), "Today is Tuesday, 17 November 2026.")
        self.assertEqual(say("what is 15 percent of 240"), "The answer is 36.")
        self.assertEqual(say("10 divided by 0"), "I can't divide by zero.")

    def test_conversions(self):
        self.assertIn("2.0234 hectares", say("convert 5 acres to hectares"))
        with helpers.network():
            self.assertIn("8,850 Indian rupees", say("100 dollars in rupees"))

    def test_timers(self):
        store = TaskStore()
        self.assertEqual(say("set a timer for 10 minutes", store=store), "Okay, timer set for 10 minutes.")
        self.assertEqual(len(store.active_timers(NOW)), 1)
        self.assertEqual(say("how much time is left on my timer", store=store),
                         "You have 10 minutes left on your timer.")
        self.assertEqual(say("cancel my timer", store=store), "Okay, I cancelled 1 timer.")
        self.assertIn("no active timers", say("check my timer", store=store))
        self.assertIn("For how long", say("set a timer"))

    def test_reminders_and_alarms(self):
        store = TaskStore()
        self.assertEqual(say("remind me to call mom at 6 pm", store=store),
                         "Okay, I'll remind you to call mom today at 6:00 PM.")
        self.assertEqual(say("set an alarm for 6 am", store=store), "Okay, alarm set for tomorrow at 6:00 AM.")
        self.assertIn("call mom, today at 6:00 PM", say("show my reminders", store=store))
        self.assertIn("When should I remind you", say("remind me to call mom"))
        self.assertEqual(say("clear my reminders", store=store), "Okay, I cleared 2 reminders.")

    def test_notes(self):
        store = TaskStore()
        self.assertEqual(say("take a note buy milk", store=store), "Okay, I saved your note: buy milk.")
        self.assertEqual(say("what are my notes", store=store), "Your notes: 1, buy milk.")
        self.assertEqual(say("clear my notes", store=store), "Okay, I deleted 1 note.")
        self.assertIn("What should I note", say("make a note"))

    def test_lists(self):
        store = TaskStore()
        self.assertEqual(say("add milk to my shopping list", store=store), "Added milk to your shopping list.")
        say("add call bank to my to do list", store=store)
        self.assertEqual(say("what's on my shopping list", store=store), "Your shopping list: milk.")
        self.assertEqual(say("show my tasks", store=store), "Your to-do list: call bank.")
        self.assertIn("cleared your shopping list", say("clear my shopping list", store=store))
        self.assertIn("empty", say("what's on my shopping list", store=store))

    def test_dry_run_changes_nothing(self):
        store = TaskStore()
        for text in ("set a timer for 5 minutes", "take a note hi", "my name is Rahul",
                     "remind me to call mom at 6 pm", "add milk to my shopping list"):
            run(text, store=store, update=False)
        self.assertEqual((store.active_timers(NOW), store.notes(), store.profile,
                          store.active_reminders(), store.todos("shopping")), ([], [], {}, [], []))


class TestLiveTools(unittest.TestCase):
    def test_weather_for_a_city_and_for_the_saved_city(self):
        store = TaskStore()
        with helpers.network():
            self.assertIn("Right now in Tokyo it is 28 degrees", say("what's the weather in Tokyo", store=store))
            self.assertIn("Got it, you live in Pune", say("I live in Pune", store=store))
            self.assertIn("Right now in Pune", say("will it rain today", store=store))

    def test_weather_needs_a_city(self):
        self.assertIn("Which city", say("what's the weather"))

    def test_unknown_city_is_a_friendly_error(self):
        with helpers.network():
            result = run("what's the weather in Atlantis")
        self.assertIn("could not find a place called Atlantis", result["reply"])
        self.assertTrue(result["warning"])

    def test_time_in_another_city(self):
        with helpers.network():
            self.assertRegex(say("what time is it in Tokyo"), r"in Tokyo, on \w+day\.")

    def test_news(self):
        with helpers.network():
            self.assertIn("Here are the top headlines: 1. Big event happens, from The Hindu", say("latest news"))
            self.assertIn("headlines about cricket", say("news about cricket"))

    def test_network_down_gives_friendly_message(self):
        with mock.patch("modules.weather_module.get_json", side_effect=ServiceError("Could not connect.")):
            result = run("weather in Tokyo")
        self.assertEqual(result["reply"], "Could not connect.")


class TestOfflineChat(unittest.TestCase):
    def test_wikipedia_fallback(self):
        with helpers.network():
            result = run("who is Sundar Pichai")
        self.assertTrue(result["reply"].startswith("According to Wikipedia: Pichai Sundararajan"))
        self.assertEqual(result["tool"], "wikipedia")

    def test_without_ai_or_topic(self):
        self.assertEqual(say("write me a poem about the rain"), OFFLINE_CHAT)

    def test_wikipedia_failure(self):
        with mock.patch("modules.wiki_module.get_json", side_effect=ServiceError("down")):
            result = run("who is Sundar Pichai")
        self.assertEqual(result["reply"], OFFLINE_CHAT)
        self.assertEqual(result["warning"], "down")

    def test_empathy_and_jokes(self):
        self.assertIn("I'm sorry you're feeling that way", say("I feel very sad today"))
        self.assertIn(say("tell me a joke"), JOKES)

    def test_canned_replies_in_other_languages(self):
        self.assertTrue(say("hello", settings={"language": "Telugu"}).startswith("నమస్కారం"))
        self.assertTrue(say("thanks", settings={"language": "Hindi"}).startswith("धन्यवाद"))


class TestLanguage(unittest.TestCase):
    def test_reply_language(self):
        self.assertEqual(reply_language_for("Telugu", "English (Latin)"), "Telugu")
        self.assertEqual(reply_language_for(AUTO, "Telugu"), "Telugu")
        self.assertEqual(reply_language_for(AUTO, "Hindi/Marathi (Devanagari)"), "Hindi")
        self.assertEqual(reply_language_for(None, "English (Latin)"), "English (India)")
        self.assertEqual(reply_language_for(AUTO, "none"), "English (India)")

    def test_auto_mode_follows_the_script_you_speak(self):
        result = run("నమస్కారం ఎలా ఉన్నారు")
        self.assertEqual((result["script"], result["reply_language"]), ("Telugu", "Telugu"))


class TestWithAi(unittest.TestCase):
    def test_chat_uses_the_model_with_your_profile(self):
        store = TaskStore()
        store.set_profile("name", "Rahul")
        with mock.patch("modules.llm_module.post_json", return_value=helpers.GEMINI_OK) as post:
            result = run("explain gravity to a child", GEMINI, store)
            system = post.call_args[0][1]["system_instruction"]["parts"][0]["text"]
            run("explain gravity", {**GEMINI, "language": "Telugu"}, store)
            telugu_system = post.call_args[0][1]["system_instruction"]["parts"][0]["text"]
        self.assertEqual((result["reply"], result["used_llm"], result["tool"]), ("Spoken answer", True, "chat"))
        self.assertIn("Rahul", system)
        self.assertIn("same language the user speaks", system)
        self.assertIn("Reply in Telugu.", telugu_system)

    def test_google_search_only_for_gemini(self):
        with mock.patch("modules.llm_module.post_json", return_value=helpers.GEMINI_OK) as post:
            run("who won the match yesterday", {**GEMINI, "search": True})
        self.assertEqual(post.call_args[0][1]["tools"], [{"google_search": {}}])
        groq_ok = {"choices": [{"message": {"content": "Groq says hi"}}]}
        with mock.patch("modules.llm_module.post_json", return_value=groq_ok) as post:
            result = run("who won the match yesterday", {"provider": "groq", "api_key": "G", "search": True})
        self.assertEqual(result["reply"], "Groq says hi")
        self.assertNotIn("tools", post.call_args[0][1])

    def test_conversation_history_and_mood_are_sent(self):
        history = [("my dog is sick", "I'm sorry to hear that."), ("what should I do", "Call a vet.")]
        with mock.patch("modules.llm_module.post_json", return_value=helpers.GEMINI_OK) as post:
            run("I feel very sad today", GEMINI, history=history)
        payload = post.call_args[0][1]
        self.assertEqual([c["role"] for c in payload["contents"]], ["user", "model", "user", "model", "user"])
        self.assertIn("upset or stressed", payload["system_instruction"]["parts"][0]["text"])

    def test_weather_facts_are_worded_by_the_model(self):
        with helpers.network(), mock.patch("modules.llm_module.post_json", return_value=helpers.GEMINI_OK) as post:
            result = run("should I carry an umbrella in Tokyo", GEMINI)
        self.assertEqual((result["reply"], result["used_llm"]), ("Spoken answer", True))
        self.assertIn("Right now in Tokyo", post.call_args[0][1]["contents"][-1]["parts"][0]["text"])

    def test_english_tools_do_not_call_the_model(self):
        with mock.patch("modules.llm_module.post_json") as post:
            self.assertEqual(say("set a timer for 5 minutes", settings=GEMINI), "Okay, timer set for 5 minutes.")
            self.assertEqual(say("what is 12 times 7", settings=GEMINI), "The answer is 84.")
        post.assert_not_called()

    def test_other_languages_get_tool_results_translated(self):
        store = TaskStore()
        with mock.patch("modules.llm_module.post_json", return_value=helpers.GEMINI_OK) as post:
            result = run("set a timer for 5 minutes", {**GEMINI, "language": "Hindi"}, store)
        self.assertEqual(result["reply"], "Spoken answer")
        self.assertEqual(len(store.active_timers(NOW)), 1)
        self.assertIn("Hindi", post.call_args[0][1]["system_instruction"]["parts"][0]["text"])

    def test_backup_provider_takes_over(self):
        def fake_post(url, payload, headers=None, params=None, timeout=60):
            if "generativelanguage" in url:
                raise ServiceError("Quota finished.", 429)
            return {"choices": [{"message": {"content": "Backup answer"}}]}

        settings = {**GEMINI, "backups": [{"provider": "groq", "api_key": "G"}]}
        with mock.patch("modules.llm_module.post_json", fake_post):
            result = run("explain gravity", settings)
        self.assertEqual(result["reply"], "Backup answer")
        self.assertIn("groq", result["warning"])

    def test_model_failure_falls_back_to_offline(self):
        failing = mock.Mock(side_effect=ServiceError("Down.", 500))
        with mock.patch("modules.llm_module.post_json", failing):
            result = run("explain gravity", GEMINI)
        self.assertEqual(result["reply"], OFFLINE_CHAT)
        self.assertEqual(result["warning"], "Down.")
        self.assertFalse(result["used_llm"])

    def test_jokes_come_from_the_model_when_available(self):
        with mock.patch("modules.llm_module.post_json", return_value=helpers.GEMINI_OK):
            self.assertEqual(say("tell me a joke", settings=GEMINI), "Spoken answer")


if __name__ == "__main__":
    unittest.main()
