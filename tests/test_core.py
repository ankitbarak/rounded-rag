from pathlib import Path

from grounded.chunking import chunk_text
from grounded.evaluate import evaluate
from grounded.retrieval import retrieve


def test_chunks_have_stable_source_line_ranges():
    chunks = chunk_text("a\nb\nc\nd", "guide.md", max_lines=3, overlap=1)
    assert chunks[0].citation == "guide.md:L1-L3"
    assert chunks[1].citation == "guide.md:L3-L4"


def test_retrieval_ranks_relevant_passage():
    chunks = chunk_text("The sky is blue.\n\nRecords are retained for 30 days.", "policy.md")
    result = retrieve("records retained days", chunks)
    assert result[0][0].source == "policy.md"


def test_evaluation_reports_metrics(tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.md").write_text("Records retained for 30 days.")
    questions = tmp_path / "questions.jsonl"
    questions.write_text('{"question":"records retained days","relevant_sources":["policy.md"]}\n')
    report = evaluate(docs, questions)
    assert report["recall@1"] == 1
    assert report["mrr"] == 1
