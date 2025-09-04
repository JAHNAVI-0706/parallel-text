from utils.positive_words import positive_words
from utils.negative_words import negative_words
from utils.neutral_words import neutral_words

def score_paragraph(paragraph: str) -> dict:
    """
    Analyzes sentiment of a paragraph and returns positive, negative, neutral counts,
    overall score, and sentiment type.
    """

    words = paragraph.lower().split()

    # Count word matches
    positive_count = sum(1 for word in words if word in positive_words)
    negative_count = sum(1 for word in words if word in negative_words)
    neutral_count = sum(1 for word in words if word in neutral_words)

    # Calculate overall score
    score = positive_count - negative_count

    # Decide sentiment
    if score > 0:
        sentiment = "Positive"
    elif score < 0:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return {
        "positive": positive_count,
        "negative": negative_count,
        "neutral": neutral_count,
        "score": score,
        "sentiment": sentiment
    }
