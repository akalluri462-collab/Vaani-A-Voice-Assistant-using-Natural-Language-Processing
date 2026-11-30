"""
sentiment_module.py
-------------------
Sentiment analysis: is the message positive, negative or neutral?

Preferred method : NLTK VADER (lexicon + rules, no training needed).
Fallback method  : small word list with simple negation handling
                   (used automatically if the VADER lexicon is not installed).

Result: {"label": "positive|neutral|negative", "score": -1..1, "method": str}
Thresholds follow the VADER convention: >= 0.05 positive, <= -0.05 negative.
"""

import nltk

from modules.nlp_module import clean_text

_state = {"analyzer": None, "checked": False}

POSITIVE = {"good", "great", "happy", "love", "awesome", "nice", "excellent",
            "amazing", "wonderful", "fine", "glad", "fantastic", "best",
            "cool", "brilliant", "perfect", "excited", "enjoy", "proud",
            "relaxed", "passed"}
NEGATIVE = {"bad", "sad", "terrible", "awful", "hate", "angry", "worst",
            "horrible", "upset", "tired", "stressed", "boring", "annoying",
            "sick", "depressed", "worried", "lonely", "hopeless", "cry",
            "crying", "scared", "afraid", "anxious", "pain", "hurt", "fail",
            "failed", "failing", "fear", "nervous", "confused"}
NEGATIONS = {"not", "no", "never", "dont", "cant", "isnt", "wasnt", "aint",
             "wont", "didnt", "doesnt"}


def _get_analyzer():
    if _state["checked"]:
        return _state["analyzer"]
    _state["checked"] = True
    for attempt in range(2):
        try:
            from nltk.sentiment.vader import SentimentIntensityAnalyzer
            _state["analyzer"] = SentimentIntensityAnalyzer()
            return _state["analyzer"]
        except Exception:
            if attempt == 0:
                try:
                    nltk.download("vader_lexicon", quiet=True)
                except Exception:
                    pass
    return None


def warm_up():
    _get_analyzer()


def _label(score):
    if score >= 0.05:
        return "positive"
    if score <= -0.05:
        return "negative"
    return "neutral"


def _word_list_score(text):
    words = clean_text(text).split()
    pos = neg = 0
    for i, word in enumerate(words):
        flipped = i > 0 and words[i - 1] in NEGATIONS
        if word in POSITIVE:
            pos, neg = (pos, neg + 1) if flipped else (pos + 1, neg)
        elif word in NEGATIVE:
            pos, neg = (pos + 1, neg) if flipped else (pos, neg + 1)
    return (pos - neg) / (pos + neg + 1.0)


def analyze_sentiment(text):
    """Return {'label', 'score', 'method'} for the given text."""
    analyzer = _get_analyzer()
    if analyzer is not None:
        try:
            score = analyzer.polarity_scores(text)["compound"]
            return {"label": _label(score), "score": round(score, 2),
                    "method": "VADER"}
        except Exception:
            pass
    score = _word_list_score(text)
    return {"label": _label(score), "score": round(score, 2),
            "method": "word list"}
