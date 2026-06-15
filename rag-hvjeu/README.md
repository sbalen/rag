# RAG PoC – HvJEU Arresten

Lokale RAG-pipeline voor uitspraken van het Hof van Justitie van de EU (HvJEU) en
gerelateerde EU-regelgeving. Combineert hybrid search (dense embeddings + BM25),
parent-child chunking en cross-encoder reranking, met een Streamlit UI voor
zoeken en bronvermelding per arrest.

Alles draait volledig lokaal — geen cloud, geen API-kosten.

## Hoe het werkt

1. **Ingestie** (`ingest.py`) — leest PDFs uit `pdfs/`, splitst elke tekst in
   grote "parent" chunks (volledige context) en kleinere "child" chunks
   (voor retrieval), embedt de child chunks met `multilingual-e5-base` en
   slaat ze op in Qdrant. Daarnaast wordt een BM25-index gebouwd over de
   child chunks en als pickle opgeslagen.
2. **Retrieval** (`retrieve.py`) — voor een zoekvraag haalt `HybridRetriever`
   kandidaten op via dense search (Qdrant) én BM25, combineert ze met
   Reciprocal Rank Fusion (RRF), en herrangschikt de top resultaten met een
   cross-encoder reranker. De parent chunk wordt teruggegeven als context.
3. **UI** (`app.py`) — Streamlit-app waarmee je kunt zoeken; toont per
   resultaat de child chunk, de omliggende parent chunk en de scores
   (dense, BM25, RRF, rerank).

## Vereisten

- Python 3.11 (let op: torch heeft geen wheels voor Python 3.14 / Intel-mac
  builds nieuwer dan 2.2.2)
- Docker (voor Qdrant)

## Setup

```bash
cd rag-hvjeu

# virtuele omgeving + dependencies
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Qdrant starten
docker compose up -d
```

## Gebruik

1. Plaats de HvJEU PDFs in `pdfs/`
2. Bouw de index (eenmalig, of opnieuw na wijzigingen in `pdfs/`):

   ```bash
   .venv/bin/python ingest.py
   ```

3. Start de UI:

   ```bash
   .venv/bin/streamlit run app.py
   ```

   Open <http://localhost:8501> en zoek bijvoorbeeld op
   "artikel 17 AVG recht op vergetelheid proportionaliteit".

## Configuratie

Alle instellingen (modellen, chunk-groottes, retrieval-parameters) staan in
`config.py`:

| Instelling | Betekenis |
|---|---|
| `EMBED_MODEL` | dense embedding model (multilingual) |
| `RERANK_MODEL` | cross-encoder reranker |
| `CHILD_CHUNK_SIZE` / `CHILD_CHUNK_OVERLAP` | chunkgrootte voor retrieval |
| `PARENT_CHUNK_SIZE` | chunkgrootte voor context in de UI |
| `TOP_K_DENSE` / `TOP_K_SPARSE` / `TOP_K_RERANK` | aantal kandidaten per stap |
| `ALPHA` | gewicht dense vs. BM25 in de RRF-fusie |

## Data

`pdfs/` en de gegenereerde indexen (`data/qdrant_storage/`,
`data/bm25_index.pkl`) staan in `.gitignore` en worden lokaal opgebouwd met
`ingest.py`.
