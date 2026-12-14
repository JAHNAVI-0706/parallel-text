# Parallel Text Sentiment Analyzer

A Python sentiment analysis CLI and pipeline that scores paragraphs using a clause-aware lexicon engine (with negation, intensifier, and disjoint word-set normalization), compares sequential, threaded, and chunked multi-process execution, and persists run history to SQLite with CSV/JSON export.

## Features
- **Clause-aware NLP scoring** ([utils/sentiment_analysis.py](utils/sentiment_analysis.py)):
  - Normalizes smart quotes and hyphenated/contraction tokens (`[a-z0-9]+(?:['-][a-z0-9]+)*`).
  - Enforces mutually disjoint `POS` (4,584), `NEG` (4,720), and `NEU` (174) sets after removing stopwords, negations, intensifiers, and ambiguous overlaps.
  - Handles negation windows (e.g., `"not good"` flips polarity) reset at clause boundaries, plus intensifier boosting (`"extremely wonderful"`).
- **Multi-backend execution & benchmarking** ([utils/parallel.py](utils/parallel.py)):
  - Supports `sequential`, `thread` (`ThreadPoolExecutor`), and chunked `process` (`ProcessPoolExecutor`) backends, plus a built-in `--benchmark` mode.
- **Non-destructive SQLite run history & export** ([utils/storage.py](utils/storage.py)):
  - Tracks each execution in a `runs` table linked to per-paragraph rows in `analysis` (`run_id` foreign key), queryable via `--history`.
  - Exports scored results to `.csv` or `.json` via `--export`.
- **Configurable CLI** ([main.py](main.py)):
  - Analyze files (`--input`) or inline text (`--text`), filter previews (`--filter`), inspect extreme paragraphs (`--top`), and choose backend/worker counts.
- **Automated testing & CI**:
  - 17 `pytest` tests in [test_sentiment.py](test_sentiment.py) and GitHub Actions workflow in [.github/workflows/ci.yml](.github/workflows/ci.yml).

## Project Structure
```text
parallel-text/
├── .github/workflows/ci.yml       # Automated pytest & CLI smoke check (Python 3.11-3.13)
├── main.py                        # CLI entry point
├── data.txt                       # 4 public-domain Project Gutenberg novels (7,104 paragraphs)
├── randomparas.txt                # 50-paragraph quick sample dataset
├── test_sentiment.py              # Automated pytest suite (17 tests)
├── requirements.txt               # Python test dependency (pytest)
├── docs/                          # Legacy planning spreadsheets
│   ├── Agile_TEXT_MINER.xlsx
│   └── Unit_Test_Plan_TEXT_MINER.xlsx
└── utils/
    ├── __init__.py
    ├── positive_words.py          # Raw positive lexicon
    ├── negative_words.py          # Raw negative lexicon
    ├── neutral_words.py           # Raw neutral lexicon
    ├── sentiment_analysis.py      # Tokenizer, disjoint lexicons, clause-aware scorer, stats
    ├── parallel.py                # Sequential, thread, and chunked process backends + benchmark
    └── storage.py                 # SQLite run history + CSV/JSON export
```

## Quick Start
Install test dependency (the core application uses only the Python standard library):
```bash
pip install -r requirements.txt
```

Run the analyzer on the default corpus (`data.txt`):
```bash
python main.py
```

Analyze custom text or export results:
```bash
python main.py --text "This is wonderful!\nThis is not good." --mode sequential --export out.json
python main.py --input randomparas.txt --filter Negative --top 3 --export results.csv
python main.py --history
```

Run benchmarks and tests:
```bash
python main.py --benchmark --workers 4
python -m pytest -v
```

## Measured Benchmarks (4 Workers, Windows, Python 3.13)
- **Standard corpus (`data.txt`, 7,104 paragraphs / 360,173 words):**
  - `sequential`: `0.339s` (`1.00x`)
  - `thread`: `0.310s` (`1.10x`)
  - `process`: `0.363s` (`0.94x` — process-spawn overhead outweighs sub-second CPU work)
- **10x scaled corpus (71,040 paragraphs / ~3.6M words):**
  - `sequential`: `1.781s` (`1.00x`)
  - `thread`: `2.360s` (`0.75x` — slower due to Python GIL contention)
  - `process`: `0.874s` (`2.04x` speedup via chunked `ProcessPoolExecutor`)

## SQLite Schema
- `runs`: `id`, `created_at`, `dataset`, `mode`, `workers`, `total_paragraphs`, `total_words`, `pos_count`, `neg_count`, `neu_count`, `elapsed_seconds`
- `analysis`: `id`, `run_id` (FK -> `runs.id`), `paragraph_no`, `words`, `pos`, `neg`, `neu`, `score`, `label`
