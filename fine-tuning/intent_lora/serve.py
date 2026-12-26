"""HTTP service. MODEL_PATH=merged-model uvicorn intent_lora.serve:app"""
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from .data import load_labels
from .modeling import autocast, load_model, load_tokenizer
from .predict import predict


class RouteRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class RouteResponse(BaseModel):
    intent: str
    latency_ms: float


@asynccontextmanager
async def lifespan(app):
    path = os.environ["MODEL_PATH"]
    app.state.tok = load_tokenizer(path)
    app.state.model = load_model(path, four_bit=os.environ.get("FOUR_BIT") == "1")
    app.state.labels = load_labels()
    app.state.lock = threading.Lock()  # one request on the model at a time
    yield


app = FastAPI(title="Banking intent router", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/route", response_model=RouteResponse)
def route(body: RouteRequest, request: Request):
    s, t = request.app.state, time.perf_counter()
    with s.lock, autocast():
        intent = predict(s.model, s.tok, [body.message], s.labels)[0]
    return RouteResponse(intent=intent, latency_ms=(time.perf_counter() - t) * 1000)
