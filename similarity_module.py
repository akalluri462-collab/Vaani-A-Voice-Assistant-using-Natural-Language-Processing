"""
similarity_module.py
--------------------
Bag-of-words COSINE SIMILARITY as a fallback intent matcher: if no keyword
rule matches, compare the user's content words with short example
sentences of each intent. cosine = (a . b) / (|a| * |b|)
"""

import math
from collections import Counter

from modules.nlp_module import clean_text, get_stopwords, stem_word

THRESHOLD = 0.75

EXAMPLES = {
    "time_query": ["what hour is it", "is it late"],
    "weather": ["is it sunny", "is it sunny today", "is it going to be sunny",
                "will it be hot tomorrow", "is it cold outside"],
    "greeting": ["howdy", "hola", "sup", "hiya"],
    "farewell": ["catch you later", "gotta go", "see ya"],
    "thanks": ["much obliged", "cheers mate", "thx"],
    "joke": ["make me smile", "crack me up"],
    "news": ["anything new in the world"],
    "help": ["i am stuck", "i am confused"],
}

_index = None


def _build_index():
    stop = get_stopwords()
    index = []
    for intent, examples in EXAMPLES.items():
        for example in examples:
            words = [w for w in clean_text(example).split() if w not in stop]
            vector = Counter(stem_word(w) for w in words)
            if vector:
                index.append((intent, example, vector))
    return index


def cosine(a, b):
    dot = sum(a[k] * b[k] for k in a if k in b)
    norm = (math.sqrt(sum(v * v for v in a.values()))
            * math.sqrt(sum(v * v for v in b.values())))
    return dot / norm if norm else 0.0


def best_similar_intent(filtered_tokens, threshold=THRESHOLD):
    """Return (intent, similarity, example) or None."""
    global _index
    if not filtered_tokens:
        return None
    if _index is None:
        _index = _build_index()
    query = Counter(stem_word(t) for t in filtered_tokens)
    best = None
    for intent, example, vector in _index:
        score = cosine(query, vector)
        if score >= threshold and (best is None or score > best[1]):
            best = (intent, score, example)
    return best
