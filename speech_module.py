"""
speech_module.py
----------------
Speech to text. Three engines, all with a free option:

  google  Google web speech (free, no key). You must choose the language.
  groq    Whisper on Groq (free key). Detects the language by itself.
  gemini  Gemini audio understanding (free key). Detects the language by itself.

If the chosen engine fails, Google is used as the fallback. The audio is checked
first, so a silent or too-short recording gets a clear message.

(Mac M1/M2/M3 fix: the default FLAC converter of SpeechRecognition is Intel-only,
so SafeAudioData makes FLAC with the `soundfile` library instead.)
"""

import io
import wave

import numpy as np

from modules import llm_module
from modules.config import GROQ_WHISPER_MODEL, LANGUAGES
from modules.http_util import ServiceError, post_multipart

try:
    import soundfile as sf
except Exception:          # soundfile not installed -> default behaviour
    sf = None

MIN_SECONDS = 0.5
MIN_RMS = 60


def wav_quality(audio_bytes):
    """Friendly problem message for a bad WAV recording, or None if it looks fine."""
    try:
        with wave.open(io.BytesIO(audio_bytes)) as w:
            frames, rate, width = w.getnframes(), w.getframerate(), w.getsampwidth()
            raw = w.readframes(frames)
    except (wave.Error, EOFError):
        return None                                # not a plain WAV: skip the check
    if frames / float(rate or 1) < MIN_SECONDS:
        return ("The recording is too short. Click the mic, speak for at least one "
                "second, then click stop.")
    if width == 2:
        samples = np.frombuffer(raw, dtype="<i2")
        if samples.size and float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) < MIN_RMS:
            return ("The recording is almost silent. Check that the correct microphone "
                    "is selected and not muted, then try again.")
    return None


def transcribe_google(audio_bytes, language_code="en-IN"):
    """Google web speech. Returns (text, error)."""
    import speech_recognition as sr

    class SafeAudioData(sr.AudioData):
        def get_flac_data(self, convert_rate=None, convert_width=None):
            if sf is None:
                return super().get_flac_data(convert_rate, convert_width)
            raw = self.get_raw_data(convert_rate, convert_width)
            rate = convert_rate or self.sample_rate
            if (convert_width or self.sample_width) != 2:
                raise ValueError("Only 16-bit audio is supported")
            buffer = io.BytesIO()
            sf.write(buffer, np.frombuffer(raw, dtype="<i2"), rate, format="FLAC",
                     subtype="PCM_16")
            return buffer.getvalue()

    if not audio_bytes:
        return None, "No audio was received. Please record again."
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            recorded = recognizer.record(source)
        audio = SafeAudioData(recorded.frame_data, recorded.sample_rate, recorded.sample_width)
        text = recognizer.recognize_google(audio, language=language_code).strip()
        return (text, None) if text else (None, "Nothing was recognised. Please try again.")
    except sr.UnknownValueError:
        return None, "Sorry, I could not understand the audio. Speak clearly and try again."
    except sr.RequestError:
        return None, ("Could not reach the speech recognition service. Check your internet "
                      "connection. You can still type your question.")
    except (ValueError, EOFError):
        return None, "The audio could not be read. Please record again."
    except OSError as exc:
        if "Bad CPU type" in str(exc) or getattr(exc, "errno", None) == 86:
            return None, "Audio converter problem on this Mac. Run: pip install soundfile"
        return None, f"System error while processing audio: {exc}"
    except Exception as exc:
        return None, f"Unexpected speech error: {exc}"


def transcribe_groq(audio_bytes, api_key, language_code=None, model=GROQ_WHISPER_MODEL):
    """Whisper on Groq. language_code=None means 'detect the language'."""
    data = {"model": model, "response_format": "json", "temperature": "0"}
    if language_code:
        data["language"] = language_code
    answer = post_multipart("https://api.groq.com/openai/v1/audio/transcriptions",
                            {"file": ("speech.wav", audio_bytes, "audio/wav")}, data,
                            {"Authorization": f"Bearer {api_key}"})
    text = (answer.get("text") or "").strip()
    if not text:
        raise ServiceError("Whisper heard nothing. Please try again.")
    return text


def transcribe(audio_bytes, engine="google", language="English (India)", keys=None):
    """Speech to text with fallback. language=None (Auto) lets Whisper/Gemini detect it.
    keys = {'groq': 'key', 'gemini': ('key', model)}.
    Returns {'text', 'error', 'engine', 'notice'}."""
    keys = keys or {}
    result = {"text": None, "error": None, "engine": engine, "notice": None}
    problem = wav_quality(audio_bytes)
    if problem:
        result["error"] = problem
        return result
    cfg = LANGUAGES.get(language)
    notice = None
    try:
        if engine == "groq" and keys.get("groq"):
            result.update(text=transcribe_groq(audio_bytes, keys["groq"], cfg["code"] if cfg else None))
            return result
        if engine == "gemini" and keys.get("gemini"):
            key, model = keys["gemini"]
            result.update(text=llm_module.transcribe_gemini(audio_bytes, key, model))
            return result
        if engine in ("groq", "gemini"):
            notice = f"No {engine} key, so Google speech recognition was used."
    except ServiceError as exc:
        notice = f"{engine} speech recognition failed ({exc}). Google was used instead."
    text, error = transcribe_google(audio_bytes, cfg["stt"] if cfg else "en-IN")
    result.update(text=text, error=error, engine="google", notice=notice)
    return result
