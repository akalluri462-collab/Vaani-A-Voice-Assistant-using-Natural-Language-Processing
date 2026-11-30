import io
import math
import sys
import types
import unittest
import wave
from unittest import mock

import helpers
from modules import config, llm_module, speech_module, tts_module
from modules.http_util import ServiceError, _handle

OK = helpers.GEMINI_OK
TURNS = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
         {"role": "user", "content": "question"}]


class FakeResponse:
    def __init__(self, status, body=None, bad_json=False):
        self.status_code, self._body, self._bad = status, body, bad_json

    def json(self):
        if self._bad:
            raise ValueError("no json")
        return self._body


def make_wav(seconds=1.0, amplitude=8000, rate=16000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        n = int(seconds * rate)
        w.writeframes(b"".join(int(amplitude * math.sin(i / 8)).to_bytes(2, "little", signed=True)
                               for i in range(n)))
    return buffer.getvalue()


class TestHttpAndConfig(unittest.TestCase):
    def test_friendly_errors(self):
        for code, word in [(401, "key"), (404, "model"), (429, "quota"), (500, "error")]:
            with self.subTest(code=code), self.assertRaises(ServiceError) as ctx:
                _handle(FakeResponse(code))
            self.assertIn(word, str(ctx.exception).lower())
            self.assertEqual(ctx.exception.status, code)
        with self.assertRaises(ServiceError):
            _handle(FakeResponse(200, bad_json=True))

    def test_free_providers_are_the_default(self):
        self.assertEqual(config.FREE_PROVIDERS, ["gemini", "groq", "openrouter"])
        self.assertFalse(config.PROVIDERS["openai"]["free"])
        self.assertFalse(config.PROVIDERS["anthropic"]["free"])

    def test_languages_have_both_voices(self):
        self.assertGreaterEqual(len(config.LANGUAGES), 10)
        for name, cfg in config.LANGUAGES.items():
            with self.subTest(language=name):
                self.assertTrue(cfg["stt"] and cfg["tts"] and cfg["code"] and cfg["name"])
                self.assertTrue(cfg["voices"]["female"].endswith("Neural"))
                self.assertTrue(cfg["voices"]["male"].endswith("Neural"))
        self.assertEqual(config.SCRIPT_TO_LANGUAGE["Telugu"], "Telugu")


class TestLlmRequests(unittest.TestCase):
    def test_system_prompt(self):
        prompt = llm_module.build_system_prompt(None, {"name": "Rahul", "city": "Pune"},
                                                mood="upset or stressed")
        for part in ("Vaani", "Rahul", "Pune", "same language the user speaks", "upset or stressed",
                     "Never invent", "cannot make phone calls"):
            self.assertIn(part, prompt)
        self.assertIn("Reply in Telugu.", llm_module.build_system_prompt("Telugu"))
        self.assertIn("not known", llm_module.build_system_prompt())

    def test_gemini_search_tool(self):
        _, _, plain = llm_module.request_spec("gemini", "m", "K", "S", TURNS)
        _, _, grounded = llm_module.request_spec("gemini", "m", "K", "S", TURNS, search=True)
        self.assertNotIn("tools", plain)
        self.assertEqual(grounded["tools"], [{"google_search": {}}])

    def test_audio_goes_to_gemini_only(self):
        turn = [{"role": "user", "content": [llm_module.audio_block(b"abc"), llm_module.text_block("x")]}]
        _, _, payload = llm_module.request_spec("gemini", "m", "K", "S", turn)
        self.assertEqual(payload["contents"][0]["parts"][0]["inline_data"],
                         {"mime_type": "audio/wav", "data": "YWJj"})
        for provider in ("anthropic", "groq"):
            with self.subTest(provider=provider), self.assertRaises(ValueError):
                llm_module.request_spec(provider, "m", "K", "S", turn)

    def test_openai_format_providers(self):
        url, headers, payload = llm_module.request_spec("groq", "llama", "G", "SYS", TURNS, 300)
        self.assertEqual(url, "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer G")
        self.assertEqual(payload["max_tokens"], 300)
        url, _, payload = llm_module.request_spec("openrouter", "a:free", "O", "SYS", TURNS)
        self.assertIn("openrouter.ai", url)
        self.assertEqual(llm_module.parse_response("groq", {"choices": [{"message": {"content": " Hi "}}]}), "Hi")

    def test_empty_answers_are_errors(self):
        for provider, data in [("gemini", {"candidates": [{"content": {}}]}),
                               ("groq", {"choices": []}), ("anthropic", {"content": []})]:
            with self.subTest(provider=provider), self.assertRaises(ServiceError):
                llm_module.parse_response(provider, data)

    def test_search_is_dropped_if_the_model_refuses_it(self):
        with mock.patch("modules.llm_module.post_json", side_effect=[ServiceError("bad", 400), OK]) as post:
            text = llm_module.complete("gemini", "K", "m", "S", TURNS, search=True)
        self.assertEqual(text, "Spoken answer")
        self.assertIn("tools", post.call_args_list[0][0][1])
        self.assertNotIn("tools", post.call_args_list[1][0][1])

    def test_gemini_tries_other_models(self):
        for status in (404, 429):
            with self.subTest(status=status):
                with mock.patch("modules.llm_module.post_json", side_effect=[ServiceError("x", status), OK]) as post:
                    self.assertEqual(llm_module.complete("gemini", "K", "old", "S", TURNS), "Spoken answer")
                self.assertIn("old", post.call_args_list[0][0][0])
                self.assertIn("gemini-flash-latest", post.call_args_list[1][0][0])
        with mock.patch("modules.llm_module.post_json", side_effect=ServiceError("key", 401)) as post:
            with self.assertRaises(ServiceError):
                llm_module.complete("gemini", "K", None, "S", TURNS)
        self.assertEqual(post.call_count, 1)

    def test_candidates(self):
        settings = {"provider": "groq", "api_key": "G",
                    "backups": [{"provider": "gemini", "api_key": "K"}, {"provider": "groq", "api_key": "x"},
                                {"provider": "openrouter", "api_key": ""}]}
        found = llm_module.candidates(settings)
        self.assertEqual([c[0] for c in found], ["groq", "gemini"])
        self.assertEqual(llm_module.pick_vision(found)[0], "gemini")
        self.assertEqual(llm_module.pick_gemini(found)[0], "gemini")
        self.assertIsNone(llm_module.pick_vision([("groq", "G", None)]))
        self.assertEqual(llm_module.candidates({}), [])

    def test_ask_keeps_the_last_eight_turns(self):
        history = [(f"q{i}", f"a{i}") for i in range(12)]
        with mock.patch("modules.llm_module.post_json", return_value=OK) as post:
            llm_module.ask("now?", "gemini", "K", language="Hindi", facts="Time is 5", history=history)
        contents = post.call_args[0][1]["contents"]
        self.assertEqual(len(contents), 17)
        self.assertEqual(contents[0]["parts"][0]["text"], "q4")
        last = contents[-1]["parts"][0]["text"]
        self.assertIn("FACTS", last)
        self.assertIn("User says: now?", last)
        self.assertIn("Reply in Hindi.", post.call_args[0][1]["system_instruction"]["parts"][0]["text"])

    def test_image_and_audio_helpers(self):
        with mock.patch("modules.llm_module.post_json", return_value=OK) as post:
            llm_module.describe_image(b"img", "image/png", "What is this?", "gemini", "K")
        parts = post.call_args[0][1]["contents"][0]["parts"]
        self.assertEqual(parts[0]["inline_data"]["mime_type"], "image/png")
        self.assertIn("What is this?", parts[1]["text"])
        heard = {"candidates": [{"content": {"parts": [{"text": ' "namaste" \n'}]}}]}
        with mock.patch("modules.llm_module.post_json", return_value=heard) as post:
            self.assertEqual(llm_module.transcribe_gemini(b"wav", "K"), "namaste")
        self.assertEqual(post.call_args[0][1]["contents"][0]["parts"][0]["inline_data"]["mime_type"], "audio/wav")

    def test_list_models(self):
        gemini = {"models": [
            {"name": "models/gemini-3.8-flash", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-embedding", "supportedGenerationMethods": ["embedContent"]},
            {"name": "models/gemini-flash-image", "supportedGenerationMethods": ["generateContent"]}]}
        with mock.patch("modules.llm_module.get_json", return_value=gemini):
            self.assertEqual(llm_module.list_models("gemini", "K"), ["gemini-3.8-flash"])
        with mock.patch("modules.llm_module.get_json", return_value={"data": [
                {"id": "llama-3.3-70b-versatile"}, {"id": "whisper-large-v3"}]}):
            self.assertEqual(llm_module.list_models("groq", "K"), ["llama-3.3-70b-versatile"])


class TestSpeechToText(unittest.TestCase):
    def test_recording_quality(self):
        self.assertIsNone(speech_module.wav_quality(make_wav(1.0)))
        self.assertIn("too short", speech_module.wav_quality(make_wav(0.2)))
        self.assertIn("almost silent", speech_module.wav_quality(make_wav(1.0, amplitude=0)))
        self.assertIsNone(speech_module.wav_quality(b"not a wav file"))

    def test_groq_whisper_request(self):
        with mock.patch("modules.speech_module.post_multipart", return_value={"text": " hello "}) as post:
            self.assertEqual(speech_module.transcribe_groq(b"wav", "G", "te"), "hello")
            url, files, data, headers = post.call_args[0]
        self.assertIn("audio/transcriptions", url)
        self.assertEqual(data["model"], "whisper-large-v3-turbo")
        self.assertEqual(data["language"], "te")
        self.assertEqual(headers["Authorization"], "Bearer G")
        self.assertEqual(files["file"][0], "speech.wav")
        with mock.patch("modules.speech_module.post_multipart", return_value={"text": "x"}) as post:
            speech_module.transcribe_groq(b"wav", "G", None)
        self.assertNotIn("language", post.call_args[0][2])
        with mock.patch("modules.speech_module.post_multipart", return_value={"text": " "}):
            with self.assertRaises(ServiceError):
                speech_module.transcribe_groq(b"wav", "G")

    def test_engine_choice_and_fallback(self):
        wav = make_wav(1.0)
        google = mock.patch("modules.speech_module.transcribe_google", return_value=("from google", None))
        with mock.patch("modules.speech_module.transcribe_groq", return_value="from groq") as groq:
            result = speech_module.transcribe(wav, "groq", None, {"groq": "G"})
        self.assertEqual((result["text"], result["engine"]), ("from groq", "groq"))
        self.assertIsNone(groq.call_args[0][2])                        # Auto: language detected by Whisper
        with mock.patch("modules.speech_module.transcribe_groq", side_effect=ServiceError("quota", 429)), google:
            result = speech_module.transcribe(wav, "groq", "Telugu", {"groq": "G"})
        self.assertEqual((result["text"], result["engine"]), ("from google", "google"))
        self.assertIn("failed", result["notice"])
        with google:
            result = speech_module.transcribe(wav, "groq", "Hindi", {})
        self.assertIn("No groq key", result["notice"])
        with mock.patch("modules.llm_module.transcribe_gemini", return_value="from gemini"):
            result = speech_module.transcribe(wav, "gemini", None, {"gemini": ("K", None)})
        self.assertEqual(result["text"], "from gemini")

    def test_google_gets_the_right_language_code(self):
        with mock.patch("modules.speech_module.transcribe_google", return_value=("x", None)) as google:
            speech_module.transcribe(make_wav(), "google", "Telugu")
            speech_module.transcribe(make_wav(), "google", None)
        self.assertEqual([c[0][1] for c in google.call_args_list], ["te-IN", "en-IN"])

    def test_bad_recording_stops_early(self):
        with mock.patch("modules.speech_module.transcribe_google") as google:
            result = speech_module.transcribe(make_wav(0.1), "google", "Telugu")
        self.assertIn("too short", result["error"])
        google.assert_not_called()


class TestTextToSpeech(unittest.TestCase):
    def test_clean_for_speech(self):
        spoken = tts_module.clean_for_speech(
            "**Hi!** See https://example.com now \U0001F600\n- 90% sure at \u20b9500/kg and 30\u00b0C")
        for bad in ("*", "http", "\U0001F600", "\n", "%", "\u20b9", "\u00b0"):
            self.assertNotIn(bad, spoken)
        for good in ("percent", "rupees", "degrees Celsius"):
            self.assertIn(good, spoken)
        self.assertLessEqual(len(tts_module.clean_for_speech("A sentence. " * 200)), 900)

    def test_edge_voice_and_speed(self):
        calls = []

        class FakeCommunicate:
            def __init__(self, text, voice, rate="+0%"):
                calls.append((text, voice, rate))

            async def stream(self):
                yield {"type": "audio", "data": b"AB"}
                yield {"type": "WordBoundary"}
                yield {"type": "audio", "data": b"CD"}

        fake = types.ModuleType("edge_tts")
        fake.Communicate = FakeCommunicate
        with mock.patch.dict(sys.modules, {"edge_tts": fake}):
            audio, mime, error = tts_module.synthesize("Hello there", "Telugu", "edge", "male", 1.2)
            tts_module.synthesize("Hello there", "Hindi", "edge", "female", 0.8)
        self.assertEqual((audio, mime, error), (b"ABCD", "audio/mpeg", None))
        self.assertEqual(calls[0], ("Hello there", "te-IN-MohanNeural", "+20%"))
        self.assertEqual(calls[1], ("Hello there", "hi-IN-SwaraNeural", "-20%"))

    def test_gtts_language_and_slow_speech(self):
        seen = []

        class FakeGTTS:
            def __init__(self, text, lang, tld, slow):
                seen.append((lang, tld, slow))

            def write_to_fp(self, buffer):
                buffer.write(b"MP3")

        fake = types.ModuleType("gtts")
        fake.gTTS = FakeGTTS
        with mock.patch.dict(sys.modules, {"gtts": fake}):
            self.assertEqual(tts_module.synthesize("Namaste", "Telugu", "gtts", speed=0.8)[0], b"MP3")
            tts_module.synthesize("Hello", "English (India)", "gtts")
        self.assertEqual(seen, [("te", "co.in", True), ("en", "co.in", False)])

    def test_fallback_and_never_raises(self):
        with mock.patch.object(tts_module, "_gtts", side_effect=RuntimeError("down")), \
                mock.patch.object(tts_module, "_edge", return_value=b"EDGE"):
            self.assertEqual(tts_module.synthesize("Hello")[0], b"EDGE")
        with mock.patch.object(tts_module, "_gtts", side_effect=RuntimeError("a")), \
                mock.patch.object(tts_module, "_edge", side_effect=ImportError("b")):
            audio, _, error = tts_module.synthesize("Hello")
        self.assertIsNone(audio)
        self.assertIn("not available", error)
        self.assertIsNone(tts_module.synthesize("  ")[0])


if __name__ == "__main__":
    unittest.main()
