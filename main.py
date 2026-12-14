import argparse
import os
from pathlib import Path
import time

from utils.parallel import analyze_all, benchmark_modes
from utils.sentiment_analysis import count_stats
from utils.storage import export_results, get_recent_runs, save_results
from web import serve_ui


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Parallel Text Sentiment Analyzer with SQLite run history and benchmarking."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "-i",
        "--input",
        help="Path to an input UTF-8 text file (defaults to data.txt or randomparas.txt).",
    )
    source.add_argument(
        "--text",
        help="Analyze an inline text string directly instead of reading a file.",
    )
    parser.add_argument(
        "--mode",
        choices=("sequential", "thread", "process"),
        default="process",
        help="Execution backend (default: process).",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=os.cpu_count() or 4,
        help="Number of worker threads or processes (default: CPU count).",
    )
    parser.add_argument(
        "--db",
        default="results.db",
        help="SQLite database path for run history (default: results.db).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not persist this run to SQLite.",
    )
    parser.add_argument(
        "--export",
        help="Optional path (.csv or .json) to export paragraph results.",
    )
    parser.add_argument(
        "--filter",
        choices=("Positive", "Negative", "Neutral"),
        help="Filter printed preview lines by sentiment label.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=0,
        help="Display top N most positive and most negative paragraphs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum number of paragraph preview rows to print (default: 10).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Benchmark sequential, thread, and process modes on the input corpus.",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="Show recent analysis runs stored in SQLite and exit.",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch the interactive Web UI dashboard instead of running in CLI mode.",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0" if "PORT" in os.environ else "127.0.0.1",
        help="Host interface for --ui server (default: 0.0.0.0 when PORT is set, else 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8000")),
        help="Port for --ui server (default: $PORT or 8000).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open a browser tab when starting --ui.",
    )
    return parser


def load_source(args: argparse.Namespace) -> tuple[str, str]:
    """Load input text and return (source_label, text)."""
    if args.text is not None:
        return "<inline>", args.text

    if args.input:
        path = Path(args.input)
    else:
        path = Path("data.txt") if Path("data.txt").exists() else Path("randomparas.txt")

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    return str(path), path.read_text(encoding="utf-8")


def print_history(db_path: str) -> None:
    """Display stored analysis runs from SQLite."""
    runs = get_recent_runs(db_path)
    if not runs:
        print(f"No runs found in {db_path}.")
        return
    print(f"Recent runs in {db_path}:")
    for r in runs:
        print(
            f"Run #{r['id']} | {r['created_at']} | {r['dataset']} | "
            f"{r['mode']}({r['workers']}) | {r['total_paragraphs']:,} paras | "
            f"+{r['pos_count']:,} / -{r['neg_count']:,} / ~{r['neu_count']:,} | "
            f"{r['elapsed_seconds']:.3f}s"
        )


def print_benchmark(paragraphs: list[str], workers: int) -> None:
    """Benchmark execution backends and print a comparison summary."""
    timings = benchmark_modes(paragraphs, workers=workers)
    baseline = timings["sequential"]
    print(f"\nBenchmark ({len(paragraphs):,} paragraphs, workers={workers}):")
    for mode, elapsed in timings.items():
        speedup = baseline / elapsed if elapsed > 0 else 0.0
        print(f"  {mode:<10} {elapsed:.3f}s  ({speedup:.2f}x vs sequential)")


def print_top_extremes(results: list[dict], paragraphs: list[str], top_n: int) -> None:
    """Print the highest and lowest scoring paragraphs."""
    indexed = list(enumerate(results, start=1))
    most_pos = sorted(indexed, key=lambda x: x[1]["score"], reverse=True)[:top_n]
    most_neg = sorted(indexed, key=lambda x: x[1]["score"])[:top_n]

    print(f"\nTop {top_n} Most Positive Paragraphs:")
    for idx, r in most_pos:
        snippet = paragraphs[idx - 1].strip()[:90]
        print(f"  Para {idx} (score {r['score']:+d}): {snippet}")

    print(f"\nTop {top_n} Most Negative Paragraphs:")
    for idx, r in most_neg:
        snippet = paragraphs[idx - 1].strip()[:90]
        print(f"  Para {idx} (score {r['score']:+d}): {snippet}")


def main(argv: list[str] | None = None) -> int:
    """Run the CLI workflow and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.ui:
        serve_ui(
            host=args.host,
            port=args.port,
            db_path=args.db,
            open_browser=not args.no_browser,
        )
        return 0

    if args.history:
        print_history(args.db)
        return 0

    dataset_name, text = load_source(args)
    paragraphs = [p for p in text.split("\n") if p.strip()]
    para_count, sent_count, word_count = count_stats(text)

    start = time.perf_counter()
    results = analyze_all(paragraphs, workers=args.workers, mode=args.mode)
    elapsed = time.perf_counter() - start

    indexed = [
        (i, r)
        for i, r in enumerate(results, start=1)
        if args.filter is None or r["label"] == args.filter
    ]
    for i, r in indexed[: max(0, args.limit)]:
        print(
            f"Para {i} -> {r['label']} | Score: {r['score']} | "
            f"(+{r['pos']}, -{r['neg']}, ~{r['neu']})"
        )

    pos_paras = sum(1 for r in results if r["label"] == "Positive")
    neg_paras = sum(1 for r in results if r["label"] == "Negative")
    neu_paras = sum(1 for r in results if r["label"] == "Neutral")

    print(
        f"\nDataset ({dataset_name}): {para_count:,} paragraphs, "
        f"{sent_count:,} sentences, {word_count:,} words"
    )
    print(f"Summary: {pos_paras:,} Positive, {neg_paras:,} Negative, {neu_paras:,} Neutral")

    if not args.no_save:
        run_id = save_results(
            results,
            db_path=args.db,
            dataset=dataset_name,
            mode=args.mode,
            workers=args.workers,
            elapsed_seconds=elapsed,
        )
        print(f"Processed in {elapsed:.3f}s ({args.mode}, {args.workers} workers) -> saved run #{run_id} to {args.db}")
    else:
        print(f"Processed in {elapsed:.3f}s ({args.mode}, {args.workers} workers)")

    if args.export:
        export_results(results, args.export)
        print(f"Exported {len(results):,} rows -> {args.export}")

    if args.top > 0 and results:
        print_top_extremes(results, paragraphs, args.top)

    if args.benchmark:
        print_benchmark(paragraphs, workers=args.workers)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
