import re

from .negative_words import negative_words
from .neutral_words import neutral_words
from .positive_words import positive_words

STOPWORDS = {
    "in", "up", "as", "all", "would", "you", "a", "the", "of", "to",
    "and", "is", "it", "can", "could", "for", "have", "how", "on",
    "will", "with",
}

NEGATIONS = {
    "not", "no", "never", "neither", "nor", "hardly", "barely", "scarcely",
    "without", "don't", "doesn't", "didn't", "won't", "wouldn't", "can't",
    "cannot", "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't",
    "hadn't", "shouldn't", "couldn't",
}

INTENSIFIERS = {
    "very", "extremely", "really", "truly", "deeply", "highly", "utterly",
    "completely", "incredibly", "remarkably", "especially", "exceptionally",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*")
_CLAUSE_SPLIT_RE = re.compile(r"[.,!?;:\u2014\u2013\n]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _normalize_lexicon(words: set[str]) -> set[str]:
    """Normalize lexicon entries to lowercase tokens compatible with tokenize()."""
    normalized: set[str] = set()
    for word in words:
        cleaned = word.replace("\u2019", "'").strip().lower().rstrip("!-")
        if cleaned and " " not in cleaned and _TOKEN_RE.fullmatch(cleaned):
            normalized.add(cleaned)
    return normalized - STOPWORDS - NEGATIONS - INTENSIFIERS


_RAW_POS = _normalize_lexicon(positive_words)
_RAW_NEG = _normalize_lexicon(negative_words)
_RAW_NEU = _normalize_lexicon(neutral_words)

# Enforce mutually disjoint sentiment sets so ambiguous words don't double-count.
_AMBIGUOUS = _RAW_POS & _RAW_NEG
POS = _RAW_POS - _AMBIGUOUS - _RAW_NEU
NEG = _RAW_NEG - _AMBIGUOUS - _RAW_NEU
NEU = _RAW_NEU


def tokenize(text: str) -> list[str]:
    """Lowercase text and extract word tokens (preserving internal apostrophes and hyphens)."""
    normalized = text.replace("\u2019", "'").lower()
    return _TOKEN_RE.findall(normalized)


def score_paragraph(paragraph: str) -> dict:
    """Analyze a paragraph's sentiment with clause-aware negation and intensifier handling."""
    total_words = 0
    pos = 0
    neg = 0
    neu = 0

    for clause in _CLAUSE_SPLIT_RE.split(paragraph):
        tokens = tokenize(clause)
        if not tokens:
            continue
        total_words += len(tokens)

        negate_window = 0
        boost = 1

        for word in tokens:
            if word in NEGATIONS:
                negate_window = 2
                boost = 1
                continue

            if word in INTENSIFIERS:
                boost = 2
                continue

            if word in POS:
                if negate_window > 0:
                    neg += boost
                else:
                    pos += boost
                negate_window = 0
                boost = 1
            elif word in NEG:
                if negate_window > 0:
                    pos += boost
                else:
                    neg += boost
                negate_window = 0
                boost = 1
            elif word in NEU:
                neu += 1
                negate_window = max(0, negate_window - 1)
                boost = 1
            else:
                negate_window = max(0, negate_window - 1)
                boost = 1

    score = pos - neg
    label = "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"
    return {
        "words": total_words,
        "pos": pos,
        "neg": neg,
        "neu": neu,
        "score": score,
        "label": label,
    }


def count_stats(text: str) -> tuple[int, int, int]:
    """Return (paragraph_count, sentence_count, word_count) for a text corpus."""
    paragraphs = [p for p in text.split("\n") if p.strip()]
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    words = tokenize(text)
    return len(paragraphs), len(sentences), len(words)
