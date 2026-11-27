import os
import time

from utils.parallel import analyze_all
from utils.sentiment_analysis import count_stats
from utils.storage import save_results


def main() -> None:
    data_file = "data.txt" if os.path.exists("data.txt") else "randomparas.txt"
    with open(data_file, encoding="utf-8") as f:
        text = f.read()

    paragraphs = [p for p in text.split("\n") if p.strip()]
    para_count, sent_count, word_count = count_stats(text)

    start = time.perf_counter()
    results = analyze_all(paragraphs, workers=4)
    elapsed = time.perf_counter() - start

    save_results(results)

    for i, r in enumerate(results[:10], 1):
        print(
            f"Para {i} -> {r['label']} | Score: {r['score']} | "
            f"(+{r['pos']}, -{r['neg']}, ~{r['neu']})"
        )

    pos_paras = sum(1 for r in results if r["label"] == "Positive")
    neg_paras = sum(1 for r in results if r["label"] == "Negative")
    neu_paras = sum(1 for r in results if r["label"] == "Neutral")

    print(
        f"\nDataset ({data_file}): {para_count:,} paragraphs, "
        f"{sent_count:,} sentences, {word_count:,} words"
    )
    print(f"Summary: {pos_paras:,} Positive, {neg_paras:,} Negative, {neu_paras:,} Neutral")
    print(f"Processed in {elapsed:.3f}s (4 threads) -> saved to results.db")


if __name__ == "__main__":
    main()
