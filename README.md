# Parallel Text Sentiment Analyzer

A full-stack Python sentiment analysis **Web Dashboard + CLI** that scores paragraphs using a clause-aware lexicon engine (negation windows, intensifiers, and disjoint word sets), benchmarks sequential vs. threaded vs. chunked multi-process execution, and persists run history to SQLite with CSV/JSON export — with **zero external runtime dependencies**.

## Features
- **Interactive Web Dashboard & REST API** ([web.py](web.py), [static/index.html](static/index.html)):
  - Paste text, upload `.txt` files, or run against built-in corpora (`randomparas.txt`, `data.txt`).
  - Live sentiment KPIs, distribution bar, top positive/negative highlights, filterable/searchable paragraph table, benchmark bar chart, SQLite run history browser, and one-click CSV/JSON downloads.
- **Clause-aware NLP scoring** ([utils/sentiment_analysis.py](utils/sentiment_analysis.py)):
  - Normalizes smart quotes and hyphenated/contraction tokens (`[a-z0-9]+(?:['-][a-z0-9]+)*`).
  - Enforces mutually disjoint `POS` (4,584), `NEG` (4,720), and `NEU` (174) sets after removing stopwords, negations, intensifiers, and ambiguous overlaps.
  - Handles negation windows (e.g., `"not good"` flips polarity) reset at clause boundaries, plus intensifier boosting (`"extremely wonderful"`).
- **Multi-backend execution & benchmarking** ([utils/parallel.py](utils/parallel.py)):
  - Supports `sequential`, `thread` (`ThreadPoolExecutor`), and chunked `process` (`ProcessPoolExecutor`) backends, plus built-in benchmarking.
- **Non-destructive SQLite run history & export** ([utils/storage.py](utils/storage.py)):
  - Tracks each execution in a `runs` table linked to per-paragraph rows in `analysis` (`run_id` foreign key), queryable via the Web UI or `--history`.
- **Automated testing & CI**:
  - 18 `pytest` tests in [test_sentiment.py](test_sentiment.py) (including end-to-end HTTP API & UI tests) and GitHub Actions CI in [.github/workflows/ci.yml](.github/workflows/ci.yml).

## Project Structure
```text
parallel-text/
├── .github/workflows/ci.yml       # Automated pytest & CLI smoke check (Python 3.11-3.13)
├── main.py                        # CLI & --ui launcher
├── web.py                         # Zero-dependency ThreadingHTTPServer REST API & UI server
├── static/
│   └── index.html                 # Responsive Web UI dashboard
├── data.txt                       # 4 public-domain Project Gutenberg novels (7,104 paragraphs)
├── randomparas.txt                # 50-paragraph quick sample dataset
├── test_sentiment.py              # Automated pytest suite (18 tests)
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
Install test dependency (the core Web UI and CLI use only the Python standard library):
```bash
pip install -r requirements.txt
```

### Launch the Web UI
```bash
python main.py --ui
```
Opens `http://127.0.0.1:8000` in your browser (or run `python main.py --ui --port 8080 --no-browser`).

### REST API Endpoints
| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Interactive Web UI dashboard |
| `GET` | `/api/health` | Server health check |
| `GET` | `/api/datasets` | List built-in corpora & default CPU worker count |
| `POST` | `/api/analyze` | Score text or built-in corpus (`mode`, `workers`, `save`) |
| `POST` | `/api/benchmark` | Compare `sequential`, `thread`, and `process` timings |
| `GET` | `/api/history` | List recent SQLite runs |
| `GET` | `/api/runs/<id>` | Query paragraph rows for a specific run |
| `GET` | `/api/export/<id>?format=csv\|json` | Download stored run as CSV or JSON |

### CLI Usage
```bash
python main.py
python main.py --text "This is wonderful!\nThis is not good." --mode sequential --export out.json
python main.py --input randomparas.txt --filter Negative --top 3 --export results.csv
python main.py --benchmark --workers 4
python main.py --history
python -m pytest -v
```

## Measured Benchmarks (4 Workers, Windows, Python 3.13)
- **Standard corpus (`data.txt`, 7,104 paragraphs / 360,173 words):**
  - `sequential`: `0.152s`–`0.339s` (`1.00x`)
  - `thread`: `0.253s`–`0.310s`
  - `process`: `0.363s`–`0.369s` (process-spawn overhead outweighs sub-second CPU work)
- **10x scaled corpus (71,040 paragraphs / ~3.6M words):**
  - `sequential`: `1.781s` (`1.00x`)
  - `thread`: `2.360s` (`0.75x` — slower due to Python GIL contention)
  - `process`: `0.874s` (`2.04x` speedup via chunked `ProcessPoolExecutor`)

## SQLite Schema
- `runs`: `id`, `created_at`, `dataset`, `mode`, `workers`, `total_paragraphs`, `total_words`, `pos_count`, `neg_count`, `neu_count`, `elapsed_seconds`
- `analysis`: `id`, `run_id` (FK -> `runs.id`), `paragraph_no`, `words`, `pos`, `neg`, `neu`, `score`, `label`
