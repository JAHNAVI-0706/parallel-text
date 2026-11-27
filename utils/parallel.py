from concurrent.futures import ThreadPoolExecutor

from .sentiment_analysis import score_paragraph


def analyze_all(paragraphs: list[str], workers: int = 4) -> list[dict]:
    """Score a list of paragraphs concurrently using a thread pool."""
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(score_paragraph, paragraphs))
