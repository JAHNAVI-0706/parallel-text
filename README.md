# Parallel Text Sentiment Analyzer

A Python sentiment analysis pipeline that scores paragraphs of text against cleaned positive, negative, and neutral word sets using a `ThreadPoolExecutor` worker pool and persists results to SQLite.

## What It Does
- **Tokenizes** text cleanly using regex (`[a-z']+`) to lowercase words and strip punctuation.
- **Scores** each paragraph (`score = positive_count - negative_count`) against deduplicated lowercase word sets with common stopwords removed.
- **Processes paragraphs concurrently** with `concurrent.futures.ThreadPoolExecutor`.
- **Stores** per-paragraph metrics (`paragraph_no`, `words`, `pos`, `neg`, `neu`, `score`, `label`) in a local SQLite database (`results.db`).
- **Counts corpus statistics** (paragraphs, sentences, and words).

## Project Structure
```text
parallel-text/
├── main.py                      # Entry point: runs analysis, prints summary, saves to SQLite
├── data.txt                     # 4 public-domain Project Gutenberg novels (362,394 words)
├── randomparas.txt              # 50-paragraph quick sample dataset
├── test_sentiment.py            # Automated pytest suite
├── requirements.txt             # Python dependencies (pytest)
├── Agile_TEXT_MINER.xlsx        # Planning doc for a larger planned CLI + MongoDB version
├── Unit_Test_Plan_TEXT_MINER.xlsx
└── utils/
    ├── __init__.py
    ├── positive_words.py        # 4,721 unique positive words
    ├── negative_words.py        # 4,789 unique negative words
    ├── neutral_words.py         # 177 unique neutral words
    ├── sentiment_analysis.py    # Tokenizer, paragraph scorer, and corpus stats counter
    ├── parallel.py              # ThreadPoolExecutor batch scorer
    └── storage.py               # SQLite persistence helper
```

## How to Run
Install test dependencies (only `pytest` is external; the app itself uses the Python standard library):
```bash
pip install -r requirements.txt
```

Run the analyzer from the repository root:
```bash
python main.py
```

Run the tests:
```bash
pytest -v
```

## Example Output
Running `python main.py` on `data.txt` (combined public-domain texts of *Pride and Prejudice*, *Frankenstein*, *A Tale of Two Cities*, and *Alice's Adventures in Wonderland*):
```text
Para 1 -> Neutral | Score: 0 | (+0, -0, ~0)
Para 2 -> Neutral | Score: 0 | (+1, -1, ~0)
...
Dataset (data.txt): 7,104 paragraphs, 16,113 sentences, 362,394 words
Summary: 5,305 Positive, 533 Negative, 1,266 Neutral
Processed in 0.160s (4 threads) -> saved to results.db
```

## Known Limitations & Design Notes
- **Lexicon-based scoring:** Counts individual word matches without handling negation (e.g., `"not good"`) or multi-word phrases.
- **GIL & threading:** Benchmarking `ThreadPoolExecutor` on this CPU-bound word lookup showed `0.155s` with `workers=1` vs. `0.150s` with `workers=4` because Python's GIL limits multi-thread speedups on pure-Python CPU work; `ProcessPoolExecutor` is the right next step for multi-core scaling.
- **Spreadsheets:** `Agile_TEXT_MINER.xlsx` and `Unit_Test_Plan_TEXT_MINER.xlsx` describe an earlier planned larger version (interactive CLI menu + MongoDB storage) not implemented in this codebase.
