import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("RAG_DATA_DIR", ROOT / "data"))
MODELS = Path(os.getenv("RAG_MODEL_DIR", ROOT / "models"))
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("RAG_COLLECTION", "circulars")
THREADS = int(os.getenv("RAG_THREADS", os.cpu_count() or 4))
TOP_K = int(os.getenv("RAG_TOP_K", "6"))
RETRIEVER = os.getenv("RAG_RETRIEVER", "hybrid-both")

SOURCES = json.loads((ROOT / "sources.json").read_text())
DOCUMENTS = {d["id"]: d for d in SOURCES["documents"]}
