"""Text cleaning for customer-support tickets (Week 2: data cleaning)."""
import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Keep words that carry meaning for routing (negations, question words, "can't" etc.)
KEEP = {"not", "no", "cannot", "can", "how", "where", "when", "what", "why", "change", "back"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - KEEP

_stemmer = PorterStemmer()
_placeholder = re.compile(r"\{\{.*?\}\}")       # {{Order Number}}, {{Account Type}} ...
_non_letters = re.compile(r"[^a-z\s]")
_spaces = re.compile(r"\s+")


def clean_text(text: str, stem: bool = True) -> str:
    """lowercase -> drop placeholders -> keep letters -> remove stop-words -> stem."""
    text = str(text).lower()
    text = _placeholder.sub(" ", text)
    text = text.replace("'", "")               # can't -> cant
    text = _non_letters.sub(" ", text)
    tokens = [t for t in _spaces.sub(" ", text).strip().split() if t not in STOP_WORDS and len(t) > 1]
    if stem:
        tokens = [_stemmer.stem(t) for t in tokens]
    return " ".join(tokens)


if __name__ == "__main__":
    for s in ["I can't cancel purchase {{Order Number}}!!", "where is my refund??", "I was charged TWICE for my invoice"]:
        print(f"{s!r:50} -> {clean_text(s)!r}")
