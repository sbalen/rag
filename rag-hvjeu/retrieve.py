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
