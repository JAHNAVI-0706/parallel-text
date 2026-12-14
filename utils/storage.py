import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the runs and analysis tables if missing, migrating legacy schemas."""
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            dataset TEXT NOT NULL,
            mode TEXT NOT NULL,
            workers INTEGER NOT NULL,
            total_paragraphs INTEGER NOT NULL,
            total_words INTEGER NOT NULL,
            pos_count INTEGER NOT NULL,
            neg_count INTEGER NOT NULL,
            neu_count INTEGER NOT NULL,
            elapsed_seconds REAL NOT NULL
        )"""
    )

    existing_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(analysis)").fetchall()
    }
    if existing_cols and "run_id" not in existing_cols:
        conn.execute("ALTER TABLE analysis ADD COLUMN run_id INTEGER")

    conn.execute(
        """CREATE TABLE IF NOT EXISTS analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            paragraph_no INTEGER NOT NULL,
            words INTEGER NOT NULL,
            pos INTEGER NOT NULL,
            neg INTEGER NOT NULL,
            neu INTEGER NOT NULL,
            score INTEGER NOT NULL,
            label TEXT NOT NULL
        )"""
    )


def save_results(
    results: list[dict],
    db_path: str = "results.db",
    *,
    dataset: str = "unknown",
    mode: str = "thread",
    workers: int = 4,
    elapsed_seconds: float = 0.0,
) -> int:
    """Persist an analysis run and its paragraph rows to SQLite, returning the run_id."""
    conn = sqlite3.connect(db_path)
    try:
        _ensure_schema(conn)
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        total_words = sum(r["words"] for r in results)
        pos_count = sum(1 for r in results if r["label"] == "Positive")
        neg_count = sum(1 for r in results if r["label"] == "Negative")
        neu_count = sum(1 for r in results if r["label"] == "Neutral")

        cursor = conn.execute(
            """INSERT INTO runs (
                created_at, dataset, mode, workers,
                total_paragraphs, total_words, pos_count, neg_count, neu_count, elapsed_seconds
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                created_at,
                dataset,
                mode,
                workers,
                len(results),
                total_words,
                pos_count,
                neg_count,
                neu_count,
                elapsed_seconds,
            ),
        )
        run_id = int(cursor.lastrowid)

        conn.executemany(
            """INSERT INTO analysis (
                run_id, paragraph_no, words, pos, neg, neu, score, label
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (run_id, i, r["words"], r["pos"], r["neg"], r["neu"], r["score"], r["label"])
                for i, r in enumerate(results, start=1)
            ],
        )
        conn.commit()
        return run_id
    finally:
        conn.close()


def get_recent_runs(db_path: str = "results.db", limit: int = 10) -> list[dict]:
    """Fetch recent analysis runs ordered newest-first."""
    if not Path(db_path).exists():
        return []
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_schema(conn)
        rows = conn.execute(
            "SELECT * FROM runs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_run(db_path: str = "results.db", run_id: int | None = None) -> dict | None:
    """Fetch metadata for a single run (defaults to the latest run)."""
    if not Path(db_path).exists():
        return None
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_schema(conn)
        if run_id is None:
            row = conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        else:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def query_results(
    db_path: str = "results.db",
    *,
    run_id: int | None = None,
    label: str | None = None,
    limit: int | None = 20,
) -> list[dict]:
    """Query stored paragraph rows for a given run (defaults to latest run)."""
    if not Path(db_path).exists():
        return []
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_schema(conn)
        if run_id is None:
            latest = conn.execute("SELECT id FROM runs ORDER BY id DESC LIMIT 1").fetchone()
            if latest is None:
                return []
            run_id = int(latest["id"])

        sql = (
            "SELECT paragraph_no, words, pos, neg, neu, score, label "
            "FROM analysis WHERE run_id = ?"
        )
        params: list[object] = [run_id]
        if label is not None:
            sql += " AND label = ?"
            params.append(label)
        sql += " ORDER BY paragraph_no ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)

        rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def export_results(results: list[dict], output_path: str) -> None:
    """Export paragraph sentiment results to CSV or JSON based on file extension."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()

    indexed_rows = [
        {"paragraph_no": i, **row}
        for i, row in enumerate(results, start=1)
    ]

    if suffix == ".json":
        path.write_text(json.dumps(indexed_rows, indent=2), encoding="utf-8")
        return

    if suffix == ".csv":
        fieldnames = ["paragraph_no", "words", "pos", "neg", "neu", "score", "label"]
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(indexed_rows)
        return

    raise ValueError(f"Unsupported export format {suffix!r}; expected .csv or .json")
