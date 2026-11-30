import os
import tempfile
import unittest
import xml.etree.ElementTree  # noqa: F401
from datetime import datetime, timedelta
from unittest import mock

import helpers
from modules import clock_module, convert_module, news_module, weather_module, wiki_module
from modules.calc_module import extract_math, safe_eval
from modules.http_util import ServiceError
from modules.tasks_module import TaskStore
from modules.timeparse_module import (describe_when, format_duration, parse_duration,
                                      parse_when, strip_time_phrases)

NOW = datetime(2026, 11, 17, 14, 0)


class TestTimeParsing(unittest.TestCase):
    def test_durations(self):
        cases = {"set a timer for 1 hour 30 minutes": 5400, "timer for half an hour": 1800,
                 "ten minutes": 600, "twenty five minutes": 1500, "45 seconds": 45,
                 "an hour and a half": 5400, "a quarter of an hour": 900}
        for text, seconds in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_duration(text), seconds)
        self.assertIsNone(parse_duration("hello there"))

    def test_when(self):
        cases = {"remind me at 6 pm": datetime(2026, 11, 17, 18, 0),
                 "in 45 minutes": datetime(2026, 11, 17, 14, 45),
                 "tomorrow at 9 am": datetime(2026, 11, 18, 9, 0),
                 "at 8 p.m.": datetime(2026, 11, 17, 20, 0),
                 "wake me up at 6 am": datetime(2026, 11, 18, 6, 0),   # already passed today
                 "meet at 14:30": datetime(2026, 11, 17, 14, 30),
                 "tonight at 8": datetime(2026, 11, 17, 20, 0)}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_when(text, NOW), expected)
        self.assertIsNone(parse_when("call mom", NOW))

    def test_strip_and_describe(self):
        self.assertEqual(strip_time_phrases("call mom at 6 pm tomorrow please"), "call mom")
        self.assertEqual(describe_when(datetime(2026, 11, 17, 18, 0), NOW), "today at 6:00 PM")
        self.assertEqual(describe_when(datetime(2026, 11, 18, 9, 0), NOW), "tomorrow at 9:00 AM")
        self.assertIn("Friday 20 November", describe_when(datetime(2026, 11, 20, 9, 0), NOW))
        self.assertEqual(format_duration(5400), "1 hour 30 minutes")
        self.assertEqual(format_duration(45), "45 seconds")


class TestCalculator(unittest.TestCase):
    def test_spoken_maths(self):
        cases = {"what is 15 percent of 240": "36", "12 times 7": "84",
                 "square root of 144": "12", "what is 2 to the power of 10": "1,024",
                 "5 + 3": "8", "calculate 1,000 plus 250": "1,250", "whats (4+6)*3": "30",
                 "what is 7 divided by 2": "3.5", "9 squared": "81"}
        for text, result in cases.items():
            with self.subTest(text=text):
                self.assertEqual(extract_math(text)["result"], result)

    def test_not_maths(self):
        for text in ["call 9876543210", "I have 2 apples", "set a timer for 10 minutes",
                     "it happened on 2026-11-12", "hello", ""]:
            with self.subTest(text=text):
                self.assertIsNone(extract_math(text))

    def test_division_by_zero_and_dangerous_input(self):
        self.assertIn("divide by zero", extract_math("10 divided by 0")["error"])
        self.assertIsNone(extract_math("what is 9 to the power of 999"))
        for evil in ["__import__('os').system('ls')", "open('x')", "2**99999999"]:
            with self.subTest(evil=evil), self.assertRaises((ValueError, SyntaxError)):
                safe_eval(evil)


class TestConverter(unittest.TestCase):
    def test_parse_and_unit_text(self):
        cases = {
            "convert 5 acres to hectares": "5 acres is 2.0234 hectares.",
            "how many kilometres in 5 miles": "5 miles is 8.0467 kilometres.",
            "100 pounds to kg": "100 pounds is 45.3592 kilograms.",
            "what is 98.6 fahrenheit in celsius": "98.6 degrees Fahrenheit is 37 degrees Celsius.",
            "10 km/h to mph": "10 kilometres per hour is 6.2137 miles per hour.",
            "1 hour in minutes": "1 hour is 60 minutes.",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                request = convert_module.parse_conversion(text)
                self.assertEqual(request["kind"], "unit")
                self.assertEqual(convert_module.conversion_text(request), expected)

    def test_currency_uses_live_rate(self):
        request = convert_module.parse_conversion("100 dollars to rupees")
        self.assertEqual((request["kind"], request["from"], request["to"]), ("currency", "USD", "INR"))
        with mock.patch("modules.convert_module.get_json", helpers.fake_get_json):
            text = convert_module.conversion_text(request)
        self.assertIn("8,850 Indian rupees", text)
        self.assertIn("European Central Bank", text)

    def test_pound_is_weight_or_money_by_context(self):
        self.assertEqual(convert_module.parse_conversion("100 pounds to kg")["kind"], "unit")
        self.assertEqual(convert_module.parse_conversion("100 pounds to rupees")["kind"], "currency")

    def test_not_a_conversion(self):
        for text in ["5 apples to oranges", "hello", "what time is it", "10 miles to dollars"]:
            with self.subTest(text=text):
                self.assertIsNone(convert_module.parse_conversion(text))

    def test_missing_rate_is_a_friendly_error(self):
        with mock.patch("modules.convert_module.get_json", return_value={"rates": {}}):
            with self.assertRaises(ServiceError):
                convert_module.convert_currency(10, "USD", "INR")


class TestTaskStore(unittest.TestCase):
    def test_timers_fire_once(self):
        store = TaskStore()
        store.add_timer(600, now=NOW)
        self.assertEqual(round(store.active_timers(NOW)[0]["remaining"]), 600)
        self.assertEqual(store.collect_due(NOW + timedelta(minutes=5)), [])
        self.assertEqual(store.collect_due(NOW + timedelta(minutes=11)), [("timer", "10 minutes")])
        self.assertEqual(store.collect_due(NOW + timedelta(minutes=12)), [])
        self.assertEqual(store.active_timers(NOW), [])

    def test_cancel_timers(self):
        store = TaskStore()
        store.add_timer(60, now=NOW)
        store.add_timer(120, now=NOW)
        self.assertEqual(store.cancel_timers(), 2)
        self.assertEqual(store.collect_due(NOW + timedelta(hours=1)), [])

    def test_reminders(self):
        store = TaskStore()
        store.add_reminder("call mom", NOW + timedelta(hours=4))
        store.add_reminder("take medicine", NOW + timedelta(hours=1))
        self.assertEqual([r["text"] for r in store.active_reminders()], ["take medicine", "call mom"])
        self.assertEqual(store.collect_due(NOW + timedelta(hours=2)), [("reminder", "take medicine")])
        self.assertEqual(store.clear_reminders(), 1)

    def test_notes_and_lists(self):
        store = TaskStore()
        store.add_note("buy milk")
        store.add_todo("eggs", "shopping")
        store.add_todo("call bank")
        self.assertEqual([n["text"] for n in store.notes()], ["buy milk"])
        self.assertEqual(store.todos("shopping"), ["eggs"])
        self.assertEqual(store.clear_todos("shopping"), 1)
        self.assertEqual(store.todos("shopping"), [])
        self.assertEqual(store.clear_notes(), 1)

    def test_everything_survives_a_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.json")
            store = TaskStore(path)
            store.set_profile("name", "Rahul")
            store.add_note("hello")
            store.add_reminder("call mom", NOW)
            again = TaskStore(path)
            self.assertEqual(again.profile["name"], "Rahul")
            self.assertEqual(len(again.notes()), 1)
            self.assertEqual(len(again.active_reminders()), 1)

    def test_damaged_file_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.json")
            with open(path, "w") as f:
                f.write("{not json")
            self.assertEqual(TaskStore(path).notes(), [])


class TestLiveTools(unittest.TestCase):
    def test_weather_text(self):
        with mock.patch("modules.weather_module.get_json", helpers.fake_get_json):
            report = weather_module.weather_report("Tokyo")
        text = report["text"]
        for part in ("Tokyo", "28 degrees", "partly cloudy", "feeling like 31", "70 percent",
                     "Carry an umbrella", "Tomorrow: mainly clear"):
            self.assertIn(part, text)

    def test_weather_unknown_city_and_bad_data(self):
        with mock.patch("modules.weather_module.get_json", helpers.fake_get_json):
            with self.assertRaises(ServiceError):
                weather_module.geocode("Atlantis")
        with self.assertRaises(ServiceError):
            weather_module.weather_text("X", {"current": {}, "daily": {}})

    def test_time_in_another_city(self):
        with mock.patch("modules.weather_module.get_json", helpers.fake_get_json):
            text = clock_module.time_in_place("Tokyo")
        self.assertRegex(text, r"^It is \d{1,2}:\d{2} (AM|PM) in Tokyo, on \w+day\.$")

    def test_local_time_and_date(self):
        self.assertEqual(clock_module.time_text(NOW), "It is 2:00 PM.")
        self.assertEqual(clock_module.date_text(NOW), "Today is Tuesday, 17 November 2026.")

    def test_wikipedia_summary(self):
        with mock.patch("modules.wiki_module.get_json", helpers.fake_get_json):
            result = wiki_module.summary("sundar pichai", "en", 2)
        self.assertEqual(result["title"], "Sundar Pichai")
        self.assertTrue(result["text"].endswith("CEO of Alphabet."))
        self.assertNotIn("Madurai", result["text"])
        with mock.patch("modules.wiki_module.get_json", return_value=[]):
            with self.assertRaises(ServiceError):
                wiki_module.summary("zzzz")

    def test_news_headlines(self):
        items = news_module.parse_headlines(helpers.NEWS_XML, 5)
        self.assertEqual(items[0], {"title": "Big event happens", "source": "The Hindu"})
        self.assertEqual(items[1], {"title": "Another story", "source": "BBC News"})
        self.assertEqual(items[2]["source"], "")
        text = news_module.headlines_text(items[:2])
        self.assertIn("1. Big event happens, from The Hindu", text)
        with self.assertRaises(ServiceError):
            news_module.parse_headlines("not xml")


if __name__ == "__main__":
    unittest.main()
