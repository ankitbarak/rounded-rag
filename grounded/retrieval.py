import re
from rank_bm25 import BM25Okapi

from grounded.chunking import Chunk

TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def retrieve(question: str, chunks: list[Chunk], top_k: int = 4) -> list[tuple[Chunk, float]]:
    if not chunks or not tokenize(question):
        return []
    model = BM25Okapi([tokenize(chunk.text) for chunk in chunks])
    scores = model.get_scores(tokenize(question))
    ranked = sorted(enumerate(scores), key=lambda pair: (-pair[1], pair[0]))
    return [(chunks[i], float(score)) for i, score in ranked[:max(0, top_k)] if score > 0]
