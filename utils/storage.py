import sqlite3


def save_results(results: list[dict], db_path: str = "results.db") -> None:
    """Persist paragraph sentiment analysis results into a SQLite database."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DROP TABLE IF EXISTS analysis")
        conn.execute(
            """CREATE TABLE analysis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                paragraph_no INTEGER,
                words INTEGER,
                pos INTEGER,
                neg INTEGER,
                neu INTEGER,
                score INTEGER,
                label TEXT
            )"""
        )
        conn.executemany(
            "INSERT INTO analysis (paragraph_no, words, pos, neg, neu, score, label) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (i + 1, r["words"], r["pos"], r["neg"], r["neu"], r["score"], r["label"])
                for i, r in enumerate(results)
            ],
        )
        conn.commit()
    finally:
        conn.close()
