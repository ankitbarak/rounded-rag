# Grounded — local document Q&A with citations

Grounded is a small, inspectable retrieval-augmented generation demo. Add Markdown or text files, ask a question, and get an answer tied to exact source passages. It runs locally with Ollama; no hosted API key or vector database is needed.

## Why this project

RAG demos often hide the retrieval step. Grounded exposes chunking, lexical ranking, evidence selection, and citation rendering so the behavior can be understood and evaluated. It is deliberately compact enough to extend in an interview or portfolio walkthrough.

## Features

- Local chat generation through Ollama's HTTP API
- Transparent BM25 retrieval with source and line citations
- File upload and persistent local document library
- Evidence preview and a retrieval-only mode
- Small evaluation set support with recall-at-k metrics
- Streamlit interface and a command-line ingestion/evaluation workflow

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2
streamlit run app.py
```

Set `OLLAMA_MODEL` to use another locally installed Ollama model. Documents are stored under `data/documents/`; do not put private material in a public repository.

## Evaluate retrieval

Put JSONL records in `eval/questions.jsonl`, one per line:

```json
{"question":"How are records retained?","relevant_sources":["handbook.md"]}
```

Run `python -m grounded.evaluate`. The report prints recall@1, recall@3, and reciprocal rank. This evaluates retrieval only; it does not claim that generated answers are factually correct.

## Design

`grounded/chunking.py` keeps stable line ranges. `grounded/retrieval.py` ranks chunks with BM25. `grounded/answering.py` sends only retrieved evidence to Ollama and asks it to abstain when evidence is insufficient. The UI always renders source links alongside the response.

## Limitations

Lexical retrieval can miss paraphrases. The demo has no authentication and is intended for local use. Generation quality depends on the selected local model. Add embedding retrieval, access controls, and a broader evaluation set before adapting it for a team or production.

## License

MIT. See [LICENSE](LICENSE).
