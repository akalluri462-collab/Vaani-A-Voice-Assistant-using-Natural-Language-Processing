"""
One-time download of the NLTK data used by this project.
Run:  python download_nltk_data.py      (internet needed)

If a download fails the app still works: every module has a fallback.
Mac tip: if you see CERTIFICATE_VERIFY_FAILED, open
/Applications/Python 3.x/Install Certificates.command once, then re-run.
"""
import nltk

PACKAGES = [
    ("stopwords", "stop-word list"),
    ("wordnet", "lemmatization dictionary"),
    ("omw-1.4", "WordNet extra data"),
    ("averaged_perceptron_tagger_eng", "POS tagger (new NLTK)"),
    ("averaged_perceptron_tagger", "POS tagger (old NLTK)"),
    ("vader_lexicon", "sentiment lexicon (VADER)"),
]

for name, purpose in PACKAGES:
    ok = nltk.download(name, quiet=True)
    print(f"{'OK    ' if ok else 'FAILED'}  {name:35s} {purpose}")
