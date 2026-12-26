import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import config
from .generate import NOT_FOUND, Generator, check_answer
from .store import Store


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(config.TOP_K, ge=1, le=8)
    doc: str | None = None


def create_app(store=None, generator=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        app.state.store = store or Store()
        app.state.generator = generator or Generator()
        yield

    app = FastAPI(title="SEBI circular assistant", lifespan=lifespan)

    def retrieve(request: Request, query: Query):
        if query.doc and query.doc not in config.DOCUMENTS:
            raise HTTPException(422, f"unknown document {query.doc!r}")
        hits = request.app.state.store.search(query.question, query.top_k, doc=query.doc)
        for i, h in enumerate(hits, 1):
            d = config.DOCUMENTS[h["doc"]]
            h.update(ref=i, title=d["title"], url=f"{d['url']}#page={h['page_start']}")
        return hits

    @app.get("/health")
    def health(request: Request):
        try:
            count = request.app.state.store.client.count(config.COLLECTION).count
        except Exception as error:
            raise HTTPException(503, "vector database unavailable or not indexed") from error
        return {"status": "ok", "chunks": count, "retriever": config.RETRIEVER}

    @app.get("/documents")
    def documents():
        return [{k: d[k] for k in ("id", "title", "date", "page_url")} for d in config.DOCUMENTS.values()]

    @app.post("/search")
    def search(query: Query, request: Request):
        return {"passages": retrieve(request, query)}

    @app.post("/ask")
    def ask(query: Query, request: Request):
        start = time.perf_counter()
        hits = retrieve(request, query)
        retrieved = time.perf_counter()
        answer = request.app.state.generator.answer(query.question, hits) if hits else NOT_FOUND
        return {"answer": answer, "check": check_answer(answer, hits), "passages": hits,
                "seconds": {"retrieval": round(retrieved - start, 3),
                            "generation": round(time.perf_counter() - retrieved, 3)}}

    @app.post("/ask/stream")
    def ask_stream(query: Query, request: Request):
        """Newline-delimited JSON: passages first, then answer text, then the citation check."""
        hits = retrieve(request, query)

        def events():
            yield json.dumps({"passages": hits}) + "\n"
            parts = []
            for text in (request.app.state.generator.stream(query.question, hits) if hits else [NOT_FOUND]):
                parts.append(text)
                yield json.dumps({"text": text}) + "\n"
            yield json.dumps({"check": check_answer("".join(parts), hits)}) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    return app


app = create_app()
