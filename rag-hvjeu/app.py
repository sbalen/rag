# app.py

import streamlit as st
from retrieve import HybridRetriever

st.set_page_config(page_title="HvJEU Arresten", page_icon="=", layout="wide")
st.title("HvJEU Arresten - RAG Zoeken")
st.caption("Hybrid search (dense + BM25) - Parent-child chunking - Cross-encoder reranking")

@st.cache_resource(show_spinner="Modellen laden...")
def load_retriever():
    return HybridRetriever()

retriever = load_retriever()

query = st.text_input(
    label="Zoekvraag of zoektermen",
    placeholder="Bijv. 'artikel 17 AVG recht op vergetelheid proportionaliteit'",
)

if query:
    with st.spinner("Zoeken en reranken..."):
        results = retriever.retrieve(query)

    if not results:
        st.warning("Geen relevante passages gevonden.")
    else:
        st.success(f"{len(results)} passages gevonden na reranking")
        st.divider()

        for i, r in enumerate(results):
            label = f"{i+1}. {r['filename']} - rerank: {r['rerank_score']:.3f} / rrf: {r.get('rrf_score', 0):.4f}"
            with st.expander(label, expanded=(i == 0)):
                col_main, col_meta = st.columns([3, 1])

                with col_main:
                    st.markdown("##### Retrieval chunk")
                    st.info(r["child_text"])
                    st.markdown("##### Context (parent chunk)")
                    parent = r["parent_text"]
                    child = r["child_text"]
                    if child in parent:
                        display = parent.replace(child, f"**:orange[{child}]**")
                    else:
                        display = parent
                    st.markdown(display)

                with col_meta:
                    st.markdown("##### Scores")
                    st.metric("Rerank", f"{r['rerank_score']:.4f}")
                    st.metric("RRF", f"{r.get('rrf_score', 0):.4f}")
                    if "score_dense" in r:
                        st.metric("Dense", f"{r['score_dense']:.4f}")
                    if "score_sparse" in r:
                        st.metric("BM25", f"{r['score_sparse']:.4f}")
                    st.markdown("##### Arrest")
                    st.code(r["filename"], language=None)
