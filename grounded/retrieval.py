import re
from rank_bm25 import BM25Okapi

from grounded.chunking import Chunk

TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def retrieve(question: str, chunks: list[Chunk], top_k: int = 4) -> list[tuple[Chunk, float]]:
    query_tokens = tokenize(question)
    if not chunks or not query_tokens:
        return []
    model = BM25Okapi([tokenize(chunk.text) for chunk in chunks])
    scores = model.get_scores(query_tokens)
    # BM25 can assign zero or negative scores in a tiny corpus when query terms
    # have zero IDF. Fall back to normalized token overlap in that case.
    if not any(score > 0 for score in scores):
        query = set(query_tokens)
        scores = [len(query.intersection(tokenize(chunk.text))) / len(query) for chunk in chunks]
    ranked = sorted(enumerate(scores), key=lambda pair: (-pair[1], pair[0]))
    return [(chunks[i], float(score)) for i, score in ranked[:max(0, top_k)] if score > 0]
