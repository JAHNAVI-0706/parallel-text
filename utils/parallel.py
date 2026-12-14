from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import time
from typing import Literal

from .sentiment_analysis import score_paragraph

ExecutionMode = Literal["sequential", "thread", "process"]


def _score_batch(batch: list[str]) -> list[dict]:
    """Score a chunk of paragraphs inside a worker process or thread."""
    return [score_paragraph(p) for p in batch]


def _chunk_paragraphs(paragraphs: list[str], num_chunks: int) -> list[list[str]]:
    """Split paragraphs into roughly even contiguous batches."""
    if not paragraphs:
        return []
    chunk_size = max(1, (len(paragraphs) + num_chunks - 1) // num_chunks)
    return [paragraphs[i : i + chunk_size] for i in range(0, len(paragraphs), chunk_size)]


def analyze_all(
    paragraphs: list[str],
    workers: int = 4,
    mode: ExecutionMode = "thread",
) -> list[dict]:
    """Score paragraphs sequentially or concurrently using threads or processes."""
    if not paragraphs:
        return []
    if workers < 1:
        raise ValueError("workers must be >= 1")

    if mode == "sequential" or workers == 1:
        return [score_paragraph(p) for p in paragraphs]

    if mode == "thread":
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(executor.map(score_paragraph, paragraphs))

    if mode == "process":
        # Chunk paragraphs so IPC overhead stays low on Windows/macOS spawn pools.
        chunks = _chunk_paragraphs(paragraphs, workers * 4)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results: list[dict] = []
            for batch_result in executor.map(_score_batch, chunks):
                results.extend(batch_result)
            return results

    raise ValueError(f"Unsupported execution mode: {mode!r}")


def benchmark_modes(
    paragraphs: list[str],
    workers: int = 4,
) -> dict[str, float]:
    """Measure execution time (seconds) across sequential, thread, and process modes."""
    timings: dict[str, float] = {}
    for mode in ("sequential", "thread", "process"):
        start = time.perf_counter()
        analyze_all(paragraphs, workers=workers, mode=mode)
        timings[mode] = time.perf_counter() - start
    return timings
