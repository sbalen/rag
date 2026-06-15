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
