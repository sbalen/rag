# RAG PoC – HvJEU Arresten
## Project voor Claude Code

---

## Doel

Bouw een lokale RAG-pipeline voor 190 HvJEU-arresten (PDF) met:
- Hybrid search (dense embeddings + BM25)
- Parent-child chunking
- Cross-encoder reranking
- Streamlit UI met bronvermelding per arrest

Alles draait **volledig lokaal** — geen cloud, geen API-kosten.

Dit is een PoC. De architectuur is bewust gekozen zodat hij later schaalt naar duizenden nationale vonnissen en EDPB-documenten zonder herbouw.

---

## Stack

| Component | Keuze | Reden |
|---|---|---|
| PDF parsing | `pymupdf` (fitz) | Snel, betrouwbaar voor gescande en digitale PDFs |
| Embeddings | `intfloat/multilingual-e5-base` | Dekt NL/FR/DE/EN in HvJEU arresten, lokaal |
| Sparse search | `rank_bm25` (BM25Okapi) | Kritisch voor ECLI-nummers, artikelverwijzingen |
| Vector store | `qdrant-client` + Qdrant Docker | Native hybrid search, schaalt later naar SPLADE |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Snel lokaal, goed op juridische zinnen |
| UI | `streamlit` | Werkende demo in één file |

---

## Projectstructuur

```
rag-hvjeu/
├── PROJECT.md
├── requirements.txt
├── docker-compose.yml
├── config.py
├── ingest.py
├── retrieve.py
├── app.py
├── pdfs/                    # plaats hier de 190 HvJEU PDFs
└── data/
    ├── bm25_index.pkl
    └── qdrant_storage/
```

---

## Stap 1 – Omgeving opzetten

### `requirements.txt`

```
pymupdf==1.24.5
sentence-transformers==3.0.1
rank-bm25==0.2.2
qdrant-client==1.10.1
streamlit==1.36.0
numpy==1.26.4
torch==2.3.1
tqdm==4.66.4
```

### `docker-compose.yml`

```yaml
services:
  qdrant:
    image: qdrant/qdrant:v1.10.1
    ports:
      - "6333:6333"
    volumes:
      - ./data/qdrant_storage:/qdrant/storage
```

### Installeren

```bash
pip install -r requirements.txt
docker compose up -d
```

---

## Stap 2 – `config.py`

```python
# config.py

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "hvjeu"

EMBED_MODEL = "intfloat/multilingual-e5-base"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Chunking
# HvJEU arresten hebben lange overwegingen — ruimere chunks dan standaard
CHILD_CHUNK_SIZE = 300       # woorden — voor retrieval
CHILD_CHUNK_OVERLAP = 50     # overlap zodat overwegingen niet worden doorgeknipt
PARENT_CHUNK_SIZE = 1200     # woorden — volledige redeneercontext naar UI

# Retrieval
TOP_K_DENSE = 20
TOP_K_SPARSE = 20
TOP_K_RERANK = 5
ALPHA = 0.55                 # iets meer gewicht BM25 dan standaard vanwege exacte juridische termen

PDF_DIR = "pdfs"
BM25_INDEX_PATH = "data/bm25_index.pkl"
```

---

## Stap 3 – `ingest.py`

```python
# ingest.py

import os
import pickle
import uuid
from pathlib import Path
from tqdm import tqdm

import fitz  # pymupdf
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from config import (
    QDRANT_URL, COLLECTION_NAME, EMBED_MODEL,
    CHILD_CHUNK_SIZE, CHILD_CHUNK_OVERLAP, PARENT_CHUNK_SIZE,
    PDF_DIR, BM25_INDEX_PATH,
)


def extract_text(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    return "\n".join(page.get_text() for page in doc)


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(start + size, len(words))
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end == len(words):
            break
        start += size - overlap
    return chunks


def build_records(text: str, filename: str) -> list[dict]:
    parents = chunk_words(text, PARENT_CHUNK_SIZE, overlap=80)
    records = []
    for p_idx, parent_text in enumerate(parents):
        parent_id = str(uuid.uuid4())
        children = chunk_words(parent_text, CHILD_CHUNK_SIZE, CHILD_CHUNK_OVERLAP)
        for c_idx, child_text in enumerate(children):
            records.append({
                "child_id": str(uuid.uuid4()),
                "parent_id": parent_id,
                "child_text": child_text,
                "parent_text": parent_text,
                "filename": filename,
                "parent_index": p_idx,
                "child_index": c_idx,
            })
    return records


def main():
    os.makedirs("data", exist_ok=True)

    print("Embedding model laden...")
    embedder = SentenceTransformer(EMBED_MODEL)
    vector_size = embedder.get_sentence_embedding_dimension()

    print("Qdrant collection aanmaken...")
    client = QdrantClient(url=QDRANT_URL)
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing:
        print(f"  Bestaande collection '{COLLECTION_NAME}' verwijderd.")
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )

    pdf_files = sorted(Path(PDF_DIR).glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"Geen PDFs gevonden in '{PDF_DIR}/'")
    print(f"{len(pdf_files)} PDFs gevonden.")

    all_records = []
    for pdf_path in tqdm(pdf_files, desc="PDF parsing"):
        text = extract_text(str(pdf_path))
        records = build_records(text, pdf_path.name)
        all_records.extend(records)
    print(f"Totaal: {len(all_records)} child chunks.")

    print("Embeddings genereren...")
    child_texts = [r["child_text"] for r in all_records]
    prefixed = [f"passage: {t}" for t in child_texts]
    embeddings = []
    for i in tqdm(range(0, len(prefixed), 64), desc="Embedding batches"):
        vecs = embedder.encode(prefixed[i:i+64], normalize_embeddings=True)
        embeddings.extend(vecs)

    print("Opslaan in Qdrant...")
    points = [
        PointStruct(
            id=r["child_id"],
            vector=emb.tolist(),
            payload={
                "child_text": r["child_text"],
                "parent_text": r["parent_text"],
                "filename": r["filename"],
                "parent_index": r["parent_index"],
                "child_index": r["child_index"],
            },
        )
        for r, emb in zip(all_records, embeddings)
    ]
    for i in tqdm(range(0, len(points), 100), desc="Qdrant upload"):
        client.upsert(collection_name=COLLECTION_NAME, points=points[i:i+100])

    print("BM25 index bouwen...")
    tokenized = [t.lower().split() for t in child_texts]
    bm25 = BM25Okapi(tokenized)
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "records": all_records}, f)

    print(f"\nKlaar. {len(all_records)} chunks geindexeerd in '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    main()
```

---

## Stap 4 – `retrieve.py`

```python
# retrieve.py

import pickle
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient

from config import (
    QDRANT_URL, COLLECTION_NAME, EMBED_MODEL, RERANK_MODEL,
    TOP_K_DENSE, TOP_K_SPARSE, TOP_K_RERANK, ALPHA, BM25_INDEX_PATH,
)


class HybridRetriever:
    def __init__(self):
        print("Retriever laden...")
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL)
        self.client = QdrantClient(url=QDRANT_URL)
        with open(BM25_INDEX_PATH, "rb") as f:
            data = pickle.load(f)
        self.bm25 = data["bm25"]
        self.bm25_records = data["records"]
        print("Klaar.")

    def _dense(self, query: str) -> list[dict]:
        vec = self.embedder.encode(f"query: {query}", normalize_embeddings=True)
        hits = self.client.search(
            collection_name=COLLECTION_NAME,
            query_vector=vec.tolist(),
            limit=TOP_K_DENSE,
            with_payload=True,
        )
        return [
            {
                "id": h.id,
                "child_text": h.payload["child_text"],
                "parent_text": h.payload["parent_text"],
                "filename": h.payload["filename"],
                "score_dense": h.score,
            }
            for h in hits
        ]

    def _sparse(self, query: str) -> list[dict]:
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        top_idx = np.argsort(scores)[::-1][:TOP_K_SPARSE]
        max_score = scores[top_idx[0]] if scores[top_idx[0]] > 0 else 1.0
        results = []
        for idx in top_idx:
            if scores[idx] == 0:
                break
            r = self.bm25_records[idx]
            results.append({
                "id": r["child_id"],
                "child_text": r["child_text"],
                "parent_text": r["parent_text"],
                "filename": r["filename"],
                "score_sparse": float(scores[idx] / max_score),
            })
        return results

    def _rrf(self, dense: list[dict], sparse: list[dict], k: int = 60) -> list[dict]:
        fused: dict = {}
        for rank, r in enumerate(dense):
            uid = r["id"]
            fused.setdefault(uid, {**r, "rrf_score": 0.0})
            fused[uid]["rrf_score"] += ALPHA * (1.0 / (k + rank + 1))
        for rank, r in enumerate(sparse):
            uid = r["id"]
            fused.setdefault(uid, {**r, "rrf_score": 0.0})
            fused[uid]["rrf_score"] += (1 - ALPHA) * (1.0 / (k + rank + 1))
        return sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)

    def retrieve(self, query: str) -> list[dict]:
        dense = self._dense(query)
        sparse = self._sparse(query)
        candidates = self._rrf(dense, sparse)[:max(TOP_K_DENSE, TOP_K_SPARSE)]
        pairs = [(query, c["child_text"]) for c in candidates]
        scores = self.reranker.predict(pairs)
        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)
        return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:TOP_K_RERANK]
```

---

## Stap 5 – `app.py`

```python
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
```

---

## Uitvoeren

```bash
# 1. Qdrant starten
docker compose up -d

# 2. PDFs ingesten (eenmalig, ~5-10 min voor 190 arresten)
python ingest.py

# 3. UI starten
streamlit run app.py
# open http://localhost:8501
```

---

## Instructies voor Claude Code

1. Maak de map `rag-hvjeu/` aan als projectroot
2. Maak submappen `pdfs/` en `data/` aan
3. Schrijf alle bestanden exact zoals gespecificeerd: `requirements.txt`, `docker-compose.yml`, `config.py`, `ingest.py`, `retrieve.py`, `app.py`
4. Voer uit: `pip install -r requirements.txt`
5. Controleer of Docker beschikbaar is; zo ja: `docker compose up -d`
6. Meld aan de gebruiker: "Plaats de 190 HvJEU PDFs in de map pdfs/ en voer daarna python ingest.py uit."
7. Voer `ingest.py` NIET zelf uit — de gebruiker moet eerst de PDFs plaatsen

---

## Schaalbaarheidspad (buiten scope PoC)

Wanneer nationale vonnissen en EDPB-documenten worden toegevoegd:

| Nu (PoC) | Later (productie) |
|---|---|
| BM25 in memory (pickle) | Qdrant sparse vectors (SPLADE/BM42) |
| Word-based chunking | Sentence-aware met spacy nl_core_news_lg |
| multilingual-e5-base | multilingual-e5-large voor hogere kwaliteit |
| Geen antwoordgeneratie | Anthropic API met top-5 parent chunks als context |
| Geen filtering | Metadata filter op documenttype (HvJEU / nationaal / EDPB) |
