import re

from .negative_words import negative_words
from .neutral_words import neutral_words
from .positive_words import positive_words

STOPWORDS = {
    "in", "up", "as", "all", "would", "you", "a", "the", "of", "to",
    "and", "is", "it", "can", "could", "for", "have", "how", "on",
    "will", "with",
}

POS = {w.lower() for w in positive_words} - STOPWORDS
NEG = {w.lower() for w in negative_words} - STOPWORDS
NEU = {w.lower() for w in neutral_words} - STOPWORDS


def tokenize(text: str) -> list[str]:
    """Lowercase text and extract word tokens (letters and apostrophes)."""
    return re.findall(r"[a-z']+", text.lower())


def score_paragraph(paragraph: str) -> dict:
    """Analyze a paragraph's sentiment using positive, negative, and neutral word sets."""
    words = tokenize(paragraph)
    pos = sum(1 for w in words if w in POS)
    neg = sum(1 for w in words if w in NEG)
    neu = sum(1 for w in words if w in NEU)
    score = pos - neg
    label = "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"
    return {
        "words": len(words),
        "pos": pos,
        "neg": neg,
        "neu": neu,
        "score": score,
        "label": label,
    }


def count_stats(text: str) -> tuple[int, int, int]:
    """Return (paragraph_count, sentence_count, word_count) for a text corpus."""
    paragraphs = [p for p in text.split("\n") if p.strip()]
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    words = re.findall(r"[A-Za-z']+", text)
    return len(paragraphs), len(sentences), len(words)
