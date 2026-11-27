from utils.parallel import analyze_all
from utils.sentiment_analysis import count_stats, score_paragraph, tokenize
from utils.storage import save_results


def test_tokenize_removes_punctuation():
    assert tokenize("Amazing, soup.") == ["amazing", "soup"]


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


def test_parallel_matches_sequential():
    paragraphs = [
        "This is wonderful and amazing.",
        "This is terrible and awful.",
        "The table is here.",
    ]
    assert analyze_all(paragraphs, workers=2) == [score_paragraph(p) for p in paragraphs]


def test_save_results_sqlite(tmp_path):
    db_file = tmp_path / "test_results.db"
    results = [score_paragraph("Wonderful day"), score_paragraph("Terrible rain")]
    save_results(results, db_path=str(db_file))

    import sqlite3

    conn = sqlite3.connect(db_file)
    rows = conn.execute("SELECT paragraph_no, label FROM analysis ORDER BY paragraph_no").fetchall()
    conn.close()
    assert rows == [(1, "Positive"), (2, "Negative")]


def test_count_stats():
    text = "Hello world. How are you?\nSecond paragraph!"
    paras, sents, words = count_stats(text)
    assert paras == 2
    assert sents == 3
    assert words == 7
