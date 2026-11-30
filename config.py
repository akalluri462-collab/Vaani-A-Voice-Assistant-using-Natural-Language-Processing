"""
config.py
---------
Settings shared by all modules: paths, languages and voices, AI providers, and
how API keys are read. Keys are NEVER written in the code: they come from
environment variables / a `.env` file, or from the sidebar (session only).
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

AUTO = "Auto (detect my language)"
DEFAULT_LANGUAGE = "English (India)"

# stt  = Google speech-to-text code      tts = gTTS code
# code = ISO code (Whisper, Wikipedia)    voices = Microsoft Edge neural voices
LANGUAGES = {
    "English (India)": {"stt": "en-IN", "tts": "en", "code": "en", "name": "English",
                        "voices": {"female": "en-IN-NeerjaNeural", "male": "en-IN-PrabhatNeural"}},
    "English (US)": {"stt": "en-US", "tts": "en", "code": "en", "name": "English",
                     "voices": {"female": "en-US-JennyNeural", "male": "en-US-GuyNeural"}},
    "Telugu": {"stt": "te-IN", "tts": "te", "code": "te", "name": "Telugu",
               "voices": {"female": "te-IN-ShrutiNeural", "male": "te-IN-MohanNeural"}},
    "Hindi": {"stt": "hi-IN", "tts": "hi", "code": "hi", "name": "Hindi",
              "voices": {"female": "hi-IN-SwaraNeural", "male": "hi-IN-MadhurNeural"}},
    "Tamil": {"stt": "ta-IN", "tts": "ta", "code": "ta", "name": "Tamil",
              "voices": {"female": "ta-IN-PallaviNeural", "male": "ta-IN-ValluvarNeural"}},
    "Kannada": {"stt": "kn-IN", "tts": "kn", "code": "kn", "name": "Kannada",
                "voices": {"female": "kn-IN-SapnaNeural", "male": "kn-IN-GaganNeural"}},
    "Malayalam": {"stt": "ml-IN", "tts": "ml", "code": "ml", "name": "Malayalam",
                  "voices": {"female": "ml-IN-SobhanaNeural", "male": "ml-IN-MidhunNeural"}},
    "Marathi": {"stt": "mr-IN", "tts": "mr", "code": "mr", "name": "Marathi",
                "voices": {"female": "mr-IN-AarohiNeural", "male": "mr-IN-ManoharNeural"}},
    "Gujarati": {"stt": "gu-IN", "tts": "gu", "code": "gu", "name": "Gujarati",
                 "voices": {"female": "gu-IN-DhwaniNeural", "male": "gu-IN-NiranjanNeural"}},
    "Bengali": {"stt": "bn-IN", "tts": "bn", "code": "bn", "name": "Bengali",
                "voices": {"female": "bn-IN-TanishaaNeural", "male": "bn-IN-BashkarNeural"}},
}

# script found in the text -> language (used for "Auto" mode)
SCRIPT_TO_LANGUAGE = {"Telugu": "Telugu", "Hindi/Marathi (Devanagari)": "Hindi",
                      "Tamil": "Tamil", "Kannada": "Kannada", "Malayalam": "Malayalam",
                      "Gujarati": "Gujarati", "Bengali": "Bengali"}

# AI providers. The FREE ones are shown in the app. OpenAI and Anthropic are paid;
# they stay hidden unless SHOW_PAID_PROVIDERS=1. Model names change often: use the
# "List available models" button if a provider says "model not found".
PROVIDERS = {
    "none": {"label": "None (offline: tools and Wikipedia only)", "env": None, "model": ""},
    "gemini": {"label": "Google Gemini (free tier)", "env": "GEMINI_API_KEY",
               "model": "gemini-flash-latest", "free": True, "vision": True,
               "signup": "aistudio.google.com/apikey"},
    "groq": {"label": "Groq (free tier)", "env": "GROQ_API_KEY",
             "model": "llama-3.3-70b-versatile", "free": True, "vision": False,
             "signup": "console.groq.com/keys"},
    "openrouter": {"label": "OpenRouter (free models)", "env": "OPENROUTER_API_KEY",
                   "model": "meta-llama/llama-3.3-70b-instruct:free", "free": True,
                   "vision": False, "signup": "openrouter.ai/keys"},
    "openai": {"label": "OpenAI (paid)", "env": "OPENAI_API_KEY", "model": "gpt-4o-mini",
               "free": False, "vision": True, "signup": "platform.openai.com"},
    "anthropic": {"label": "Anthropic Claude (paid)", "env": "ANTHROPIC_API_KEY",
                  "model": "claude-haiku-5-5", "free": False, "vision": True,
                  "signup": "console.anthropic.com"},
}
FREE_PROVIDERS = [p for p, v in PROVIDERS.items() if v.get("free")]

# Free-tier limits are counted per model, so these are tried when one fails.
GEMINI_FALLBACK_MODELS = ["gemini-flash-latest", "gemini-flash-lite-latest",
                          "gemini-2.5-flash"]
GROQ_WHISPER_MODEL = "whisper-large-v3-turbo"


def load_env_file(path=None):
    """Read KEY=VALUE lines from .env into os.environ (existing values win)."""
    path = Path(path) if path else BASE_DIR / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if value.startswith("#"):              # "KEY=   # comment" means empty
            value = ""
        elif " #" in value:                    # "KEY=abc # comment"
            value = value.split(" #", 1)[0].strip()
        os.environ.setdefault(key.strip(), value.strip('"').strip("'"))


def env_value(name):
    return os.environ.get(name, "").strip() if name else ""


load_env_file()
