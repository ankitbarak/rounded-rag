import os
import requests


def answer(question: str, evidence: list[tuple[object, float]], model: str | None = None) -> str:
    if not evidence:
        return "I couldn't find relevant evidence in the indexed documents."
    context = "\n\n".join(f"[{chunk.citation}]\n{chunk.text}" for chunk, _ in evidence)
    prompt = ("Answer using only the evidence below. Cite claims with the exact bracketed source citation. "
              "If the evidence does not support an answer, say so.\n\n"
              f"Evidence:\n{context}\n\nQuestion: {question}")
    response = requests.post(
        os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate"),
        json={"model": model or os.getenv("OLLAMA_MODEL", "llama3.2"), "prompt": prompt, "stream": False},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["response"].strip()
