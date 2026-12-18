"""Text cleaning for customer-support tickets (Week 2: data cleaning)."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def clean_text(text):
    """lowercase -> remove {{placeholders}} -> keep letters only -> remove stop-words."""
    text = str(text).lower()
    text = re.sub(r"\{\{.*?\}\}", " ", text)   # {{Order Number}} -> " "
    text = re.sub(r"[^a-z\s]", " ", text)      # drop digits and punctuation
    words = [w for w in text.split() if w not in ENGLISH_STOP_WORDS and len(w) > 1]
    return " ".join(words)


if __name__ == "__main__":
    for s in ["I can't cancel purchase {{Order Number}}!!", "where is my refund??"]:
        print(f"{s!r:45} -> {clean_text(s)!r}")
