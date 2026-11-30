"""
analysis_module.py
------------------
Extra NLP tools (no downloads needed, except the optional WordNet lookup).

  * text_stats          - word / sentence counts, lexical diversity
  * extract_keywords    - most frequent content words (NLTK FreqDist)
  * summarize           - extractive summarization (frequency based)
  * edit_distance       - Levenshtein distance between two words
  * word_error_rate     - WER, the standard metric for speech recognition
  * soundex             - phonetic code (sounds-alike words)
  * detect_script       - simple language/script identification (Unicode)
  * NextWordModel       - bigram language model (next-word prediction)
  * wordnet_info        - definition / synonyms / antonyms (needs WordNet)
"""

import re
from collections import Counter, defaultdict

from modules.nlp_module import clean_text, get_stopwords


# ------------------------------------------------------------ statistics
def sentence_split(text):
    """Split text into sentences at . ! ? (simple regex, no punkt needed)."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def content_words(text):
    """Lower-case words without stop words and tiny words."""
    stop = get_stopwords()
    return [w for w in re.findall(r"[a-z]+", text.lower())
            if w not in stop and len(w) > 2]


def _frequency(words):
    try:
        from nltk.probability import FreqDist
        return FreqDist(words)
    except Exception:
        return Counter(words)


def extract_keywords(text, n=5):
    """Top-n most frequent content words: [(word, count), ...]."""
    return _frequency(content_words(text)).most_common(n)


def text_stats(text):
    words = re.findall(r"[A-Za-z']+|\d+", text)
    unique = {w.lower() for w in words}
    return {
        "characters": len(text),
        "words": len(words),
        "sentences": len(sentence_split(text)) if text.strip() else 0,
        "unique_words": len(unique),
        "lexical_diversity": round(len(unique) / len(words), 2) if words else 0.0,
        "avg_word_length": round(sum(len(w) for w in words) / len(words), 2)
        if words else 0.0,
        "longest_word": max(words, key=len) if words else "",
    }


# --------------------------------------------------------- summarization
def summarize(text, n=2):
    """Extractive summary: keep the n sentences with the best word scores."""
    sentences = sentence_split(text)
    if len(sentences) <= n:
        return sentences
    freq = _frequency(content_words(text))
    scored = []
    for index, sentence in enumerate(sentences):
        words = content_words(sentence)
        score = sum(freq[w] for w in words) / (len(words) or 1)
        scored.append((score, index))
    best = sorted(sorted(scored, reverse=True)[:n], key=lambda s: s[1])
    return [sentences[i] for _, i in best]


# ------------------------------------------------------------- distances
def _levenshtein(a, b):
    """Edit distance between two sequences (strings or word lists)."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1,            # deletion
                               current[j - 1] + 1,         # insertion
                               previous[j - 1] + (x != y)))  # substitution
        previous = current
    return previous[-1]


def edit_distance(a, b):
    """Levenshtein distance (uses NLTK if available)."""
    try:
        from nltk.metrics.distance import edit_distance as nltk_edit_distance
        return nltk_edit_distance(a, b)
    except Exception:
        return _levenshtein(a, b)


def word_error_rate(reference, hypothesis):
    """WER = (substitutions + deletions + insertions) / reference words."""
    ref = clean_text(reference).split()
    hyp = clean_text(hypothesis).split()
    errors = _levenshtein(ref, hyp)
    if ref:
        wer = errors / len(ref)
    else:
        wer = 0.0 if not hyp else 1.0
    return {"errors": errors, "reference_words": len(ref),
            "wer": round(wer, 3), "accuracy": round(max(0.0, 1 - wer), 3)}


# --------------------------------------------------------------- Soundex
_SOUNDEX = {**dict.fromkeys("BFPV", "1"), **dict.fromkeys("CGJKQSXZ", "2"),
            **dict.fromkeys("DT", "3"), "L": "4",
            **dict.fromkeys("MN", "5"), "R": "6"}


def soundex(word):
    """American Soundex code, e.g. Robert -> R163, Rupert -> R163."""
    word = re.sub(r"[^A-Za-z]", "", word).upper()
    if not word:
        return ""
    digits, previous = [], _SOUNDEX.get(word[0], "")
    for ch in word[1:]:
        code = _SOUNDEX.get(ch, "")
        if code and code != previous:
            digits.append(code)
        if ch not in "HW":          # H and W do not separate equal codes
            previous = code
    return (word[0] + "".join(digits) + "000")[:4]


def sounds_like(word, vocabulary):
    """Words in vocabulary with the same Soundex code as `word`."""
    code = soundex(word)
    return sorted(w for w in vocabulary
                  if w != word.lower() and len(w) > 2 and soundex(w) == code)


# ------------------------------------------------- language / script ID
_SCRIPTS = [
    ("Telugu", 0x0C00, 0x0C7F), ("Kannada", 0x0C80, 0x0CFF),
    ("Tamil", 0x0B80, 0x0BFF), ("Malayalam", 0x0D00, 0x0D7F),
    ("Gujarati", 0x0A80, 0x0AFF), ("Punjabi (Gurmukhi)", 0x0A00, 0x0A7F),
    ("Bengali", 0x0980, 0x09FF), ("Hindi/Marathi (Devanagari)", 0x0900, 0x097F),
    ("Arabic/Urdu", 0x0600, 0x06FF), ("Chinese/Japanese (CJK)", 0x4E00, 0x9FFF),
]


def detect_script(text):
    """Name of the dominant script, 'English (Latin)' or 'none'."""
    counts = Counter()
    for ch in text:
        if not ch.isalpha():
            continue
        code = ord(ch)
        if code < 0x250:
            counts["English (Latin)"] += 1
            continue
        for name, low, high in _SCRIPTS:
            if low <= code <= high:
                counts[name] += 1
                break
        else:
            counts["Other"] += 1
    return counts.most_common(1)[0][0] if counts else "none"


# ------------------------------------------------ next-word prediction
class NextWordModel:
    """Bigram language model: P(next word | current word) by counting."""

    def __init__(self, texts):
        self.counts = defaultdict(Counter)
        for text in texts:
            words = re.findall(r"[a-z]+", text.lower())
            for first, second in zip(words, words[1:]):
                self.counts[first][second] += 1

    def predict(self, word, k=3):
        return [w for w, _ in self.counts.get(word.lower(), Counter()).most_common(k)]

    def complete(self, text, length=5):
        """Greedy continuation of the text, one most-likely word at a time."""
        words = re.findall(r"[a-z]+", text.lower())
        generated = []
        while words and len(generated) < length:
            options = [w for w in self.predict(words[-1], 3)
                       if w not in generated[-2:]]
            if not options:
                break
            generated.append(options[0])
            words.append(options[0])
        return generated


# --------------------------------------------------------------- WordNet
def wordnet_info(word):
    """{'definition','synonyms','antonyms'} from WordNet, or None."""
    try:
        from nltk.corpus import wordnet
        synsets = wordnet.synsets(word)
        if not synsets:
            return None
        lemmas = [lem for s in synsets for lem in s.lemmas()]
        synonyms = sorted({lem.name().replace("_", " ") for lem in lemmas
                           if lem.name().lower() != word.lower()})[:6]
        antonyms = sorted({a.name().replace("_", " ")
                           for lem in lemmas for a in lem.antonyms()})[:6]
        return {"definition": synsets[0].definition(),
                "synonyms": synonyms, "antonyms": antonyms}
    except Exception:
        return None
