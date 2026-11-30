"""
nlp_module.py
-------------
NLP pre-processing with NLTK (plus Python's difflib).

Pipeline
    raw text
      -> clean (lower-case, remove punctuation)
      -> tokenize
      -> spelling correction (difflib, against the assistant's vocabulary)
      -> stop-word removal
      -> stemming (Porter)            helping -> help
      -> lemmatization (WordNet)      was -> be, mice -> mouse
      -> POS tagging (NLTK tagger)    NN, VB, JJ ...
      -> n-grams (bigrams, trigrams)
      -> sentence type (question / command / exclamation / statement)
      -> question type (what / who / when / where / why / how / yes-no)
      -> negation detection           "dont like" -> ('dont', 'like')
      -> noun-phrase chunking         "the lazy dog" (POS + RegexpParser)
      -> proper nouns and acronyms    Rahul, Rajkot, TCS (NER-lite)
      -> stemmer comparison           Porter vs Snowball vs Lancaster vs lemma
      -> bag of words and TF-IDF      which words are most important

Everything that needs a download (stopwords, wordnet, tagger) has a fallback,
so the app never crashes when offline.
"""

import difflib
import math
import re
from collections import Counter

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer

_tokenizer = RegexpTokenizer(r"[a-z0-9]+")
_stemmer = PorterStemmer()

_res = {"stopwords": None, "lemmatizer": None, "lemma_checked": False,
        "tagger_ok": None}

FALLBACK_STOPWORDS = set("""
i me my myself we our ours ourselves you your yours yourself yourselves he him
his himself she her hers herself it its itself they them their theirs
themselves what which who whom this that these those am is are was were be been
being have has had having do does did doing a an the and but if or because as
until while of at by for with about against between into through during before
after above below to from up down in out on off over under again further then
once here there when where why how all any both each few more most other some
such no nor not only own same so than too very s t can will just don should now
d ll m o re ve y ain aren couldn didn doesn hadn hasn haven isn ma mightn
mustn needn shan shouldn wasn weren won wouldn
""".split())

# Everyday words that must never be "corrected" (used when WordNet is missing)
COMMON_WORDS = set("""
about above after again also always another answer anything around ask asked
back because been before being best better between big both bring build call
came change check class close code college come computer could course dark day
days does done down each early easy else end enough even ever every exam exams
fast feel find fine first follow form found free from full game gave get give
going gone good great group half hand happy hard have hear heard help here high
home hope hour house idea important into just keep kind know large last late
learn leave left less life light like line list little live long look lost love
made make many marks mean meet might mind miss money month more most move much
must name names near need never next nice night note nothing number often only
open other over page part past people phone place plan play please point power
print problem project question quick quite read ready real result right room
same save school score search second seem send set share short show side since
sleep small some soon sorry sound speak start state stay still stop story study
such sure take talk teach tell test than thank thanks that their them then there
these they thing think this those thought three through time today together
told took topic topics true try turn under until upon use used user using very
voice wait walk want watch water week well went were what when where which while
whole will with without word words work world would write wrong year years
young your yourself skip quiz edit based base nose phase sloth feeling friends
""".split())

# A word that is just another word plus one of these endings is a normal
# inflection (later = late + r, friends = friend + s), not a typing mistake.
COMMON_SUFFIXES = {"s", "es", "d", "ed", "r", "er", "est", "ing", "ly", "y", "n"}

# Short forms (apostrophe removed) that must never be "corrected"
CONTRACTIONS = {
    "whats", "hows", "thats", "theres", "whos", "wheres", "lets", "dont",
    "cant", "wont", "isnt", "arent", "didnt", "doesnt", "youre", "ive",
    "ill", "wasnt", "werent", "couldnt", "shouldnt", "wouldnt",
}

POS_NAMES = {
    "NN": "noun", "NNS": "noun (plural)", "NNP": "proper noun",
    "VB": "verb", "VBD": "verb (past)", "VBG": "verb (-ing)",
    "VBN": "verb (past part.)", "VBP": "verb", "VBZ": "verb (3rd person)",
    "JJ": "adjective", "JJR": "adjective (comparative)", "RB": "adverb",
    "PRP": "pronoun", "PRP$": "possessive pronoun", "DT": "determiner",
    "IN": "preposition", "CC": "conjunction", "WP": "wh-pronoun",
    "WRB": "wh-adverb", "WDT": "wh-determiner", "MD": "modal verb",
    "UH": "interjection", "CD": "number", "TO": "to", "RP": "particle",
}


# ------------------------------------------------------------ resources
def _try_download(*packages):
    for package in packages:
        try:
            nltk.download(package, quiet=True)
        except Exception:
            pass


def get_stopwords():
    """English stop words (NLTK list, or built-in fallback)."""
    if _res["stopwords"] is not None:
        return _res["stopwords"]
    try:
        words = set(stopwords.words("english"))
    except Exception:
        _try_download("stopwords")
        try:
            words = set(stopwords.words("english"))
        except Exception:
            words = set(FALLBACK_STOPWORDS)
    _res["stopwords"] = words
    return words


def get_lemmatizer():
    """WordNet lemmatizer, or None if WordNet is unavailable."""
    if _res["lemma_checked"]:
        return _res["lemmatizer"]
    _res["lemma_checked"] = True
    for attempt in range(2):
        try:
            from nltk.stem import WordNetLemmatizer
            lemmatizer = WordNetLemmatizer()
            lemmatizer.lemmatize("tests")          # fails if data missing
            _res["lemmatizer"] = lemmatizer
            return lemmatizer
        except Exception:
            if attempt == 0:
                _try_download("wordnet", "omw-1.4")
    return None


def tagger_available():
    """True if NLTK's POS tagger data is installed."""
    if _res["tagger_ok"] is not None:
        return _res["tagger_ok"]
    for attempt in range(2):
        try:
            nltk.pos_tag(["test"])
            _res["tagger_ok"] = True
            return True
        except Exception:
            if attempt == 0:
                _try_download("averaged_perceptron_tagger_eng",
                              "averaged_perceptron_tagger")
    _res["tagger_ok"] = False
    return False


def warm_up():
    """Load/download everything once (called at app start)."""
    get_stopwords()
    get_lemmatizer()
    tagger_available()


# ------------------------------------------------------------- helpers
def clean_text(text):
    """Lower-case, drop apostrophes, replace punctuation by spaces."""
    text = text.lower()
    text = re.sub(r"['\u2019]", "", text)        # what's -> whats
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def stem_word(word):
    """Root form by chopping suffixes: helping -> help."""
    return _stemmer.stem(word)


def lemmatize_word(word):
    """Dictionary form: was -> be, mice -> mouse. Returns word if no WordNet."""
    lemmatizer = get_lemmatizer()
    if lemmatizer is None:
        return word
    try:
        as_verb = lemmatizer.lemmatize(word, "v")
        return as_verb if as_verb != word else lemmatizer.lemmatize(word, "n")
    except Exception:
        return word


def pos_tag_tokens(tokens):
    """[(token, tag), ...] or [] if the tagger is unavailable."""
    if not tokens or not tagger_available():
        return []
    try:
        return nltk.pos_tag(tokens)
    except Exception:
        return []


def make_bigrams(tokens):
    """Pairs of neighbouring words (2-grams): ['what time', 'time is']."""
    try:
        from nltk.util import ngrams
        return [" ".join(pair) for pair in ngrams(tokens, 2)]
    except Exception:
        return [" ".join(pair) for pair in zip(tokens, tokens[1:])]


# ============================================================ ADVANCED NLP
WH_TYPES = {
    "what": "what (thing / definition)", "whats": "what (thing / definition)",
    "who": "who (person)", "whos": "who (person)", "whom": "who (person)",
    "whose": "whose (ownership)", "when": "when (time)",
    "where": "where (place)", "wheres": "where (place)", "why": "why (reason)",
    "how": "how (method / manner)", "hows": "how (method / manner)",
    "which": "which (choice)",
}
YES_NO_STARTERS = {"is", "are", "am", "was", "were", "can", "could", "do",
                   "does", "did", "will", "would", "should", "shall", "may",
                   "might", "have", "has"}
COMMAND_WORDS = {"tell", "show", "give", "open", "play", "define", "summarize",
                 "summarise", "explain", "list", "make", "say", "quiz", "help",
                 "find", "calculate", "translate", "stop", "start", "call",
                 "send", "read", "write", "teach", "describe", "repeat",
                 "solve", "compare", "convert"}
NEGATORS = {"not", "no", "never", "dont", "cant", "cannot", "wont", "isnt",
            "arent", "wasnt", "werent", "didnt", "doesnt", "couldnt",
            "shouldnt", "wouldnt", "neither", "nor", "nothing", "nobody"}
POLITE_WORDS = {"please", "kindly", "thanks", "thank", "pls", "plz", "sorry"}


def make_ngrams(tokens, n=3):
    """n neighbouring words: n=3 gives trigrams ['what time is', ...]."""
    try:
        from nltk.util import ngrams
        return [" ".join(gram) for gram in ngrams(tokens, n)]
    except Exception:
        return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def sentence_type(original, tokens):
    """question / command / exclamation / statement / empty."""
    if not tokens:
        return "empty"
    if "?" in original or tokens[0] in WH_TYPES or tokens[0] in YES_NO_STARTERS:
        return "question"
    first = tokens[1] if tokens[0] == "please" and len(tokens) > 1 else tokens[0]
    if first in COMMAND_WORDS:
        return "command"
    if original.strip().endswith("!"):
        return "exclamation"
    return "statement"


def question_type(original, tokens):
    """Which kind of question: what / who / when / where / why / how / yes-no."""
    if sentence_type(original, tokens) != "question":
        return None
    for token in tokens[:3]:
        if token in WH_TYPES:
            return WH_TYPES[token]
    if tokens and tokens[0] in YES_NO_STARTERS:
        return "yes / no question"
    return "other question"


def detect_negation(tokens):
    """[(negator, next_word), ...] e.g. ('dont', 'like')."""
    return [(t, tokens[i + 1] if i + 1 < len(tokens) else "")
            for i, t in enumerate(tokens) if t in NEGATORS]


def is_polite(tokens):
    return bool(POLITE_WORDS & set(tokens))


_stemmers = {}


def stem_comparison(word):
    """The same word through Porter, Snowball, Lancaster and the lemmatizer."""
    porter = stem_word(word)
    try:
        if "snowball" not in _stemmers:
            from nltk.stem import LancasterStemmer, SnowballStemmer
            _stemmers["snowball"] = SnowballStemmer("english")
            _stemmers["lancaster"] = LancasterStemmer()
        snowball = _stemmers["snowball"].stem(word)
        lancaster = _stemmers["lancaster"].stem(word)
    except Exception:
        snowball = lancaster = porter
    return {"word": word, "porter": porter, "snowball": snowball,
            "lancaster": lancaster, "lemma": lemmatize_word(word)}


def noun_phrases(tokens, pos_tags):
    """Noun-phrase chunks. Returns (phrases, method_used)."""
    if pos_tags:
        try:
            parser = nltk.RegexpParser("NP: {<DT>?<JJ.*>*<NN.*>+}")
            tree = parser.parse(pos_tags)
            phrases = [" ".join(word for word, _ in sub.leaves())
                       for sub in tree.subtrees() if sub.label() == "NP"]
            return phrases, "POS chunking (NLTK RegexpParser)"
        except Exception:
            pass
    stop, phrases, run = get_stopwords(), [], []
    for token in tokens + [None]:
        if token is not None and token not in stop:
            run.append(token)
        elif run:
            phrases.append(" ".join(run))
            run = []
    return phrases, "content-word runs (POS tagger not installed)"


def find_names(original):
    """NER-lite: capitalised words inside a sentence + ACRONYMS."""
    proper, acronyms = [], []
    for match in re.finditer(r"[A-Za-z][A-Za-z']*", original):
        word = match.group(0)
        if word.lower().startswith("i'") or len(word) < 2:
            continue
        before = original[:match.start()].rstrip()
        at_sentence_start = (not before) or before[-1] in ".!?"
        if word.isupper():
            if word not in acronyms:
                acronyms.append(word)
        elif word[0].isupper() and not at_sentence_start:
            if word not in proper:
                proper.append(word)
    return proper, acronyms


def bag_of_words(tokens):
    """Word counts (order ignored): {'language': 2, 'time': 1}."""
    return dict(Counter(tokens))


class TfidfModel:
    """TF-IDF: a word is important if it is frequent here but rare elsewhere.

        tf  = count of the word in the sentence / words in the sentence
        idf = log((N + 1) / (documents containing the word + 1)) + 1
    """

    def __init__(self, documents):
        stop = get_stopwords()
        self.n = len(documents)
        self.df = Counter()
        for document in documents:
            terms = {w for w in re.findall(r"[a-z]+", document.lower())
                     if w not in stop and len(w) > 2}
            self.df.update(terms)

    def idf(self, term):
        return math.log((self.n + 1) / (self.df.get(term, 0) + 1)) + 1

    def top_terms(self, tokens, k=5):
        counts = Counter(tokens)
        total = len(tokens) or 1
        scores = {t: round(c / total * self.idf(t), 3)
                  for t, c in counts.items()}
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


def is_english_word(token):
    """True if WordNet knows the word (so it must not be 'corrected')."""
    if get_lemmatizer() is None:
        return False
    try:
        from nltk.corpus import wordnet
        return bool(wordnet.synsets(token))
    except Exception:
        return False


def correct_word(token, vocab_set, vocab_list):
    """Fix a likely typo using difflib.

    Safety rules - a word is only corrected if ALL are true:
      * not in the vocabulary, not a stop word, not a common English word
      * not a known WordNet word (when WordNet is installed)
      * at least 4 letters and similar length
      * same first letter (first TWO letters without WordNet)
      * similarity >= 0.75 with WordNet installed, >= 0.85 without it
    """
    if (token in vocab_set or not token.isalpha() or len(token) < 4
            or token in CONTRACTIONS or token in COMMON_WORDS
            or token in get_stopwords() or is_english_word(token)):
        return token
    has_wordnet = get_lemmatizer() is not None
    cutoff = 0.75 if has_wordnet else 0.85
    prefix = 1 if has_wordnet else 2        # letters that must stay the same
    for candidate in difflib.get_close_matches(token, vocab_list,
                                               n=5, cutoff=cutoff):
        if token.startswith(candidate) and token[len(candidate):] in COMMON_SUFFIXES:
            continue
        if candidate.startswith(token) and candidate[len(token):] in COMMON_SUFFIXES:
            continue
        if (candidate[:prefix] == token[:prefix] and len(candidate) >= 4
                and abs(len(candidate) - len(token)) <= 1):
            return candidate
    return token


# ------------------------------------------------------------- pipeline
def preprocess_text(text, vocabulary=None, tfidf_model=None):
    """Run the full NLP pipeline and return every intermediate result."""
    tokens_raw = _tokenizer.tokenize(clean_text(text))

    corrections = []
    tokens = []
    vocab_set = set(vocabulary) if vocabulary else set()
    vocab_list = sorted(vocab_set)
    for token in tokens_raw:
        fixed = correct_word(token, vocab_set, vocab_list) if vocab_set else token
        if fixed != token:
            corrections.append((token, fixed))
        tokens.append(fixed)

    stop_set = get_stopwords()
    filtered = [t for t in tokens if t not in stop_set]
    pos_tags = pos_tag_tokens(tokens)
    phrases, phrase_method = noun_phrases(tokens, pos_tags)
    proper, acronyms = find_names(text)
    comparison_words = [t for t in filtered if t.isalpha()][:6]

    return {
        "original": text,
        "cleaned": " ".join(tokens),
        "tokens": tokens,
        "corrections": corrections,
        "filtered_tokens": filtered,
        "stems": [stem_word(t) for t in tokens],
        "lemmas": [lemmatize_word(t) for t in tokens],
        "pos_tags": pos_tags,
        "bigrams": make_bigrams(tokens),
        "trigrams": make_ngrams(tokens, 3),
        "sentence_type": sentence_type(text, tokens),
        "question_type": question_type(text, tokens),
        "negations": detect_negation(tokens),
        "polite": is_polite(tokens),
        "noun_phrases": phrases,
        "noun_phrase_method": phrase_method,
        "proper_nouns": proper,
        "acronyms": acronyms,
        "stem_comparison": [stem_comparison(w) for w in comparison_words],
        "bag_of_words": bag_of_words(filtered),
        "stopword_ratio": round(1 - len(filtered) / len(tokens), 2)
        if tokens else 0.0,
        "tfidf": tfidf_model.top_terms(filtered) if tfidf_model else [],
        "lemmatizer_available": get_lemmatizer() is not None,
        "pos_available": tagger_available(),
    }
