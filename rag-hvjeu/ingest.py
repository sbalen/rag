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
