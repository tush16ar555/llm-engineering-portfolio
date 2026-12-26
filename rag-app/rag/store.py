"""Qdrant collection: named dense vectors plus a BM25 sparse vector for each chunk."""
import uuid

from qdrant_client import QdrantClient, models as q

from . import config
from .chunking import Chunk
from .embeddings import EMBEDDERS, bm25_document, bm25_query, terms

NAMESPACE = uuid.UUID("5f0c5d0e-6a55-4a53-9d8e-6b1f0f6f7a10")
MODES = ("bm25", "minilm", "nomic", "hybrid-minilm", "hybrid-nomic", "hybrid-both")
CANDIDATES = 30


def embed_text(chunk: Chunk) -> str:
    title = config.DOCUMENTS[chunk.doc]["title"]
    return f"{title} > {chunk.section}\n{chunk.text}"


class Store:
    def __init__(self, client: QdrantClient | None = None, embedders: dict | None = None):
        self.client = client or QdrantClient(url=config.QDRANT_URL, timeout=60)
        self._embedders = embedders or {}

    def embedder(self, name):
        if name not in self._embedders:
            self._embedders[name] = EMBEDDERS[name]()
        return self._embedders[name]

    def rebuild(self, chunks: list[Chunk], vectors: dict):
        """vectors: embedder name -> array with one row per chunk."""
        name = config.COLLECTION
        if self.client.collection_exists(name):
            self.client.delete_collection(name)
        self.client.create_collection(
            name,
            vectors_config={k: q.VectorParams(size=v.shape[1], distance=q.Distance.COSINE) for k, v in vectors.items()},
            sparse_vectors_config={"bm25": q.SparseVectorParams(modifier=q.Modifier.IDF)})
        self.client.create_payload_index(name, "doc", q.PayloadSchemaType.KEYWORD)
        texts = [embed_text(c) for c in chunks]
        average = sum(len(terms(t)) for t in texts) / len(texts)
        points = []
        for i, (c, t) in enumerate(zip(chunks, texts)):
            ids, weights = bm25_document(t, average)
            vector = {k: v[i].tolist() for k, v in vectors.items()}
            vector["bm25"] = q.SparseVector(indices=ids, values=weights)
            points.append(q.PointStruct(id=str(uuid.uuid5(NAMESPACE, f"{c.doc}:{c.index}")),
                                        vector=vector, payload=c.as_dict()))
        for i in range(0, len(points), 128):
            self.client.upsert(name, points[i:i + 128], wait=True)

    def search(self, question: str, k: int = config.TOP_K, mode: str = config.RETRIEVER, doc: str | None = None):
        if mode not in MODES:
            raise ValueError(f"unknown retriever {mode!r}")
        where = q.Filter(must=[q.FieldCondition(key="doc", match=q.MatchValue(value=doc))]) if doc else None
        dense = ["minilm", "nomic"] if mode == "hybrid-both" else [mode.removeprefix("hybrid-")]
        # One search for each signal; hybrid modes merge them by reciprocal rank fusion inside Qdrant.
        searches = [] if mode == "bm25" else [
            q.Prefetch(query=self.embedder(name).query(question).tolist(), using=name, limit=CANDIDATES, filter=where)
            for name in dense]
        if mode == "bm25" or mode.startswith("hybrid"):
            ids, weights = bm25_query(question)
            searches.append(q.Prefetch(query=q.SparseVector(indices=ids, values=weights), using="bm25",
                                       limit=CANDIDATES, filter=where))
        if len(searches) == 1:
            only = searches[0]
            r = self.client.query_points(config.COLLECTION, query=only.query, using=only.using,
                                         query_filter=where, limit=k, with_payload=True)
        else:
            r = self.client.query_points(config.COLLECTION, prefetch=searches, limit=k, with_payload=True,
                                         query=q.FusionQuery(fusion=q.Fusion.RRF))
        return [{**p.payload, "score": p.score} for p in r.points]
