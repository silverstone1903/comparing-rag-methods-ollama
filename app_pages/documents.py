import pandas as pd
import streamlit as st

from rag import config
from rag.config import CORPORA, doc_title
from rag.questions import EXCLUDED, load_questions
from rag.ui import get_index, page_header

page_header("Documents", "What the methods search in, and the settings they share.")

tables = {}
for key, corpus in CORPORA.items():
    index = get_index(key)
    if index is None:
        continue
    chunk_counts = pd.Series([c.doc for c in index.chunks]).value_counts()
    usable = [q.doc for q in load_questions(corpus) if q.review not in EXCLUDED]
    questions = pd.Series(usable).value_counts()
    tables[key] = pd.DataFrame(
        {
            "Document": [doc_title(d.name) for d in index.docs],
            "Pages": [len(d.page_starts) for d in index.docs],
            "Passages": [int(chunk_counts.get(i, 0)) for i in range(len(index.docs))],
            "Test questions": [int(questions.get(d.name, 0)) for d in index.docs],
            "File": [d.name for d in index.docs],
        }
    ).sort_values("Document", key=lambda s: s.str.lower())

if tables:
    everything = pd.concat(tables.values())
    with st.container(horizontal=True):
        st.metric("Documents", len(everything), border=True)
        for column in ("Pages", "Passages", "Test questions"):
            st.metric(
                column, int(everything[column].sum()), format="localized", border=True
            )

for key, table in tables.items():
    st.header(CORPORA[key].label)
    st.dataframe(
        table,
        hide_index=True,
        height="content",
        alt=f"Pages, passages and test questions for each document in {CORPORA[key].label}",
    )

st.header("Shared settings")
st.caption(
    "Only the way passages are chosen differs between methods, so the comparison stays fair."
)
st.table(
    {
        "Answers written by": config.LLM_MODEL,
        "Meaning-based search": config.EMBED_MODEL.split(":")[0],
        "Reranker": config.RERANK_MODEL.split("/")[-1],
        "Local judge": config.JUDGE_MODEL,
        "Passage size": f"{config.CHUNK_CHARS} characters, {config.CHUNK_OVERLAP} overlapping",
        "Parent-child window": f"{config.PARENT_CHARS:,} characters",
        "Text sent to the model": f"up to {config.CONTEXT_CHARS:,} characters",
        "Candidates before reranking": str(config.CANDIDATES),
        "Temperature and seed": f"{config.LLM_OPTIONS['temperature']} and {config.LLM_OPTIONS['seed']}",
        "Context window": f"{config.LLM_OPTIONS['num_ctx']:,} tokens",
    },
    border="horizontal",
    width="content",
    alt="Settings shared by all methods",
)
