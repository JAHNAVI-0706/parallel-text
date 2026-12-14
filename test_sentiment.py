import csv
import json
import sqlite3
import threading
import urllib.error
import urllib.request

import pytest

from main import main
from utils.parallel import analyze_all, benchmark_modes
from utils.sentiment_analysis import (
    NEG,
    NEU,
    POS,
    count_stats,
    score_paragraph,
    tokenize,
)
from utils.storage import export_results, get_recent_runs, query_results, save_results
from web import create_server


def test_tokenize_removes_punctuation_and_preserves_hyphens():
    assert tokenize("Amazing, soup.") == ["amazing", "soup"]
    assert tokenize("A big-hearted child\u2019s book!") == ["a", "big-hearted", "child's", "book"]


def test_lexicons_are_disjoint():
    assert POS & NEG == set()
    assert POS & NEU == set()
    assert NEG & NEU == set()


def test_stopwords_ignored():
    result = score_paragraph("in up as all would you for with have")
    assert result["pos"] == 0
    assert result["neg"] == 0
    assert result["neu"] == 0
    assert result["score"] == 0
    assert result["label"] == "Neutral"


def test_positive():
    assert score_paragraph("This is wonderful and amazing")["label"] == "Positive"


def test_negative():
    assert score_paragraph("This is terrible and awful")["label"] == "Negative"


def test_neutral():
    assert score_paragraph("The table is here")["label"] == "Neutral"


def test_negation_flips_polarity_within_clause():
    negated_pos = score_paragraph("This is not good")
    assert negated_pos["label"] == "Negative"
    assert negated_pos["neg"] == 1

    negated_neg = score_paragraph("This is not terrible")
    assert negated_neg["label"] == "Positive"
    assert negated_neg["pos"] == 1


def test_clause_boundary_resets_negation():
    result = score_paragraph("It was not good, but the ending was wonderful and amazing.")
    assert result["neg"] == 1
    assert result["pos"] == 2
    assert result["score"] == 1
    assert result["label"] == "Positive"


def test_intensifier_boosts_score():
    normal = score_paragraph("The movie is wonderful")
    boosted = score_paragraph("The movie is extremely wonderful")
    assert boosted["score"] == normal["score"] * 2


@pytest.mark.parametrize("mode", ["sequential", "thread", "process"])
def test_parallel_matches_sequential(mode):
    paragraphs = [
        "This is wonderful and amazing.",
        "This is terrible and awful.",
        "The table is here.",
        "This is not good at all.",
    ]
    assert analyze_all(paragraphs, workers=2, mode=mode) == [
        score_paragraph(p) for p in paragraphs
    ]


def test_benchmark_modes_returns_all_backends():
    timings = benchmark_modes(["Wonderful day", "Terrible rain"], workers=2)
    assert set(timings.keys()) == {"sequential", "thread", "process"}
    assert all(t >= 0 for t in timings.values())


def test_save_results_sqlite_and_run_history(tmp_path):
    db_file = tmp_path / "test_results.db"
    results_1 = [score_paragraph("Wonderful day"), score_paragraph("Terrible rain")]
    results_2 = [score_paragraph("The table is here")]

    run_1 = save_results(results_1, db_path=str(db_file), dataset="sample1.txt", mode="thread", workers=2)
    run_2 = save_results(results_2, db_path=str(db_file), dataset="sample2.txt", mode="process", workers=4)

    assert run_1 == 1
    assert run_2 == 2

    conn = sqlite3.connect(db_file)
    rows = conn.execute(
        "SELECT paragraph_no, label FROM analysis WHERE run_id = ? ORDER BY paragraph_no",
        (run_1,),
    ).fetchall()
    conn.close()
    assert rows == [(1, "Positive"), (2, "Negative")]

    runs = get_recent_runs(db_path=str(db_file))
    assert [r["id"] for r in runs] == [2, 1]
    assert query_results(db_path=str(db_file), run_id=1, label="Negative") == [
        {"paragraph_no": 2, "words": 2, "pos": 0, "neg": 1, "neu": 0, "score": -1, "label": "Negative"}
    ]


def test_export_csv_and_json(tmp_path):
    results = [score_paragraph("Wonderful day"), score_paragraph("Terrible rain")]
    csv_path = tmp_path / "out.csv"
    json_path = tmp_path / "out.json"

    export_results(results, str(csv_path))
    export_results(results, str(json_path))

    with csv_path.open(encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 2
    assert csv_rows[0]["label"] == "Positive"

    json_rows = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(json_rows) == 2
    assert json_rows[1]["label"] == "Negative"


def test_cli_text_and_export(tmp_path, capsys):
    db_file = tmp_path / "cli.db"
    export_file = tmp_path / "cli.json"

    exit_code = main(
        [
            "--text",
            "This is wonderful!\nThis is not good.",
            "--mode",
            "sequential",
            "--db",
            str(db_file),
            "--export",
            str(export_file),
        ]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "1 Positive, 1 Negative, 0 Neutral" in out
    assert export_file.exists()

    history_code = main(["--history", "--db", str(db_file)])
    assert history_code == 0
    assert "Run #1" in capsys.readouterr().out


def test_count_stats():
    text = "Hello world. How are you?\nSecond paragraph!"
    paras, sents, words = count_stats(text)
    assert paras == 2
    assert sents == 3
    assert words == 7


def test_web_ui_and_rest_api(tmp_path, monkeypatch):
    monkeypatch.setenv("PARALLEL_TEXT_QUIET_HTTP", "1")
    db_file = tmp_path / "web_test.db"
    server = create_server(host="127.0.0.1", port=0, db_path=str(db_file))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. HTML dashboard & health endpoint
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Parallel Text Sentiment Analyzer" in html

        with urllib.request.urlopen(f"{base}/api/health") as resp:
            assert json.loads(resp.read().decode("utf-8")) == {"status": "ok"}

        # 2. Analyze custom text & persist to SQLite
        req = urllib.request.Request(
            f"{base}/api/analyze",
            data=json.dumps({
                "text": "This is wonderful!\nThis is not good.",
                "mode": "sequential",
                "workers": 1,
                "save": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            analyzed = json.loads(resp.read().decode("utf-8"))
        assert analyzed["run_id"] == 1
        assert analyzed["summary"] == {"positive": 1, "negative": 1, "neutral": 0}

        # 3. History, run lookup, and CSV/JSON export
        with urllib.request.urlopen(f"{base}/api/history") as resp:
            history = json.loads(resp.read().decode("utf-8"))
        assert len(history["runs"]) == 1

        with urllib.request.urlopen(f"{base}/api/runs/1") as resp:
            run_data = json.loads(resp.read().decode("utf-8"))
        assert len(run_data["results"]) == 2

        with urllib.request.urlopen(f"{base}/api/export/1?format=csv") as resp:
            csv_text = resp.read().decode("utf-8")
        assert "paragraph_no,words,pos,neg,neu,score,label" in csv_text

        # 4. Benchmark endpoint
        bench_req = urllib.request.Request(
            f"{base}/api/benchmark",
            data=json.dumps({"text": "Wonderful day\nTerrible rain", "workers": 2}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(bench_req) as resp:
            bench = json.loads(resp.read().decode("utf-8"))
        assert [b["mode"] for b in bench["benchmark"]] == ["sequential", "thread", "process"]

        # 5. Bad dataset request returns 400
        bad_req = urllib.request.Request(
            f"{base}/api/analyze",
            data=json.dumps({"dataset": "../secret.txt"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
