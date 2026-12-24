import json
from pathlib import Path

from grounded.chunking import load_documents
from grounded.retrieval import retrieve


def evaluate(documents: Path, questions: Path, k_values=(1, 3)) -> dict:
    chunks = load_documents(documents)
    records = [json.loads(line) for line in questions.read_text().splitlines() if line.strip()]
    totals = {k: 0.0 for k in k_values}
    reciprocal_rank = 0.0
    for record in records:
        relevant = set(record["relevant_sources"])
        ranked = retrieve(record["question"], chunks, max(k_values))
        sources = [chunk.source for chunk, _ in ranked]
        for k in k_values:
            totals[k] += bool(relevant.intersection(sources[:k]))
        reciprocal_rank += next((1 / (i + 1) for i, source in enumerate(sources) if source in relevant), 0)
    count = len(records) or 1
    return {**{f"recall@{k}": round(value / count, 3) for k, value in totals.items()},
            "mrr": round(reciprocal_rank / count, 3), "questions": len(records)}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(evaluate(root / "data/documents", root / "eval/questions.jsonl"), indent=2))
