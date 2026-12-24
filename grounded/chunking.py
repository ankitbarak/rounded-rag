from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    source: str
    start_line: int
    end_line: int
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source}:L{self.start_line}-L{self.end_line}"


def chunk_text(text: str, source: str, max_lines: int = 12, overlap: int = 2) -> list[Chunk]:
    if max_lines < 1 or overlap < 0 or overlap >= max_lines:
        raise ValueError("max_lines must be positive and overlap must be in [0, max_lines)")
    lines = text.splitlines()
    if not lines:
        return []
    chunks, start = [], 0
    while start < len(lines):
        stop = min(start + max_lines, len(lines))
        body = "\n".join(lines[start:stop]).strip()
        if body:
            chunks.append(Chunk(source, start + 1, stop, body))
        if stop == len(lines):
            break
        start = stop - overlap
    return chunks


def load_documents(directory: Path) -> list[Chunk]:
    chunks = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            chunks.extend(chunk_text(path.read_text(encoding="utf-8"), path.name))
    return chunks
