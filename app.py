from pathlib import Path

import streamlit as st

from grounded.answering import answer
from grounded.chunking import load_documents
from grounded.retrieval import retrieve

ROOT = Path(__file__).parent
DOCS = ROOT / "data/documents"
DOCS.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Grounded", page_icon="📚", layout="wide")
st.title("📚 Grounded")
st.caption("Ask your local documents. Inspect the evidence behind every answer.")

with st.sidebar:
    st.header("Document library")
    upload = st.file_uploader("Add Markdown or text", type=["md", "txt"])
    if upload:
        safe_name = Path(upload.name).name
        (DOCS / safe_name).write_bytes(upload.getvalue())
        st.success(f"Saved {safe_name}")
    st.write(f"Indexed files: {len(list(DOCS.glob('*.md'))) + len(list(DOCS.glob('*.txt')))}")
    top_k = st.slider("Evidence passages", 1, 8, 4)
    retrieval_only = st.toggle("Show retrieval only", value=False)

question = st.text_input("Question", placeholder="What does the documentation say about…")
if question:
    chunks = load_documents(DOCS)
    evidence = retrieve(question, chunks, top_k)
    if not evidence:
        st.info("No matching passages found. Add a document or try different wording.")
    else:
        if retrieval_only:
            st.subheader("Retrieved evidence")
        else:
            st.subheader("Answer")
            try:
                st.write(answer(question, evidence))
            except Exception as exc:
                st.error(f"Could not reach Ollama. Start it locally and check the model setting. Details: {exc}")
            st.subheader("Evidence")
        for chunk, score in evidence:
            with st.expander(f"{chunk.citation} · relevance {score:.2f}"):
                st.code(chunk.text)
else:
    st.info("Try asking about the sample handbook, or upload your own documents.")
