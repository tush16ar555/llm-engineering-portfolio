"""Tests run against real PostgreSQL and Redis. TEST_ADMIN_DATABASE_URL is wiped and reseeded."""

import json
import os
import socket
import subprocess
import sys
import threading
import time

import httpx
import pytest
import redis
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from app.config import Settings
from app.main import create_app

ADMIN = os.environ["TEST_ADMIN_DATABASE_URL"]
APP = os.environ["TEST_DATABASE_URL"]
REDIS = os.environ.get("TEST_REDIS_URL", "redis://127.0.0.1:6379/9")


@pytest.fixture(scope="session")
def database():
    subprocess.run([sys.executable, "-m", "db.seed"], check=True, env={**os.environ, "ADMIN_DATABASE_URL": ADMIN})


@pytest.fixture
def settings(database):
    redis.from_url(REDIS).flushdb()

    def make(**kw) -> Settings:
        return Settings(_env_file=None, **{"database_url": APP, "redis_url": REDIS, "providers": "simulated", **kw})
    return make


def serve(app) -> tuple[str, callable]:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)

    def stop():
        server.should_exit = True
        thread.join(10)
    return f"http://127.0.0.1:{sock.getsockname()[1]}", stop


class Client(httpx.Client):
    def ask(self, question: str, key: str = "demo-tenant1-full") -> httpx.Response:
        return self.post("/v1/assist", json={"question": question}, headers=auth(key))


def auth(key: str = "demo-tenant1-full") -> dict:
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture
def api(settings):
    """api(**settings) starts the service on a real port and returns a client."""
    stops = []

    def start(**kw) -> Client:
        url, stop = serve(create_app(settings(**kw)))
        client = Client(base_url=url, timeout=20)
        stops.extend([stop, client.close])
        return client
    yield start
    for stop in reversed(stops):
        stop()


class Upstream:
    """A scripted model host that speaks both the OpenAI and the Anthropic wire formats."""

    def __init__(self):
        self.mode, self.calls, self.plan, self.answer = "ok", [], None, "They owe nothing."
        self.stop_reason, self.named = "end_turn", ""
        self.url, self.stop = serve(Starlette(routes=[
            Route("/v1/chat/completions", self.openai, methods=["POST"]),
            Route("/v1/messages", self.anthropic, methods=["POST"])]))

    def text(self, structured: bool) -> str:
        return json.dumps({"customer_named": self.named, "call": self.plan}) if structured else self.answer

    async def openai(self, request):
        body = await request.json()
        self.calls.append((dict(request.headers), body))
        if self.mode == "error" or (self.mode == "error_on_answer" and "response_format" not in body):
            return JSONResponse({"error": "boom"}, 500)
        text = self.text("response_format" in body)
        if body.get("stream"):
            def chunks():
                for i, piece in enumerate(text.split(" ")):
                    if self.mode == "die_midway" and i == 2:
                        raise RuntimeError("connection lost")
                    yield f'data: {json.dumps({"choices": [{"delta": {"content": piece + " "}}]})}\n\n'
                yield 'data: {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}\n\n'
                yield "data: [DONE]\n\n"
            return StreamingResponse(chunks(), media_type="text/event-stream")
        return JSONResponse({"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    async def anthropic(self, request):
        body = await request.json()
        self.calls.append((dict(request.headers), body))
        return JSONResponse({"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                             "content": [{"type": "text", "text": self.text("format" in body["output_config"])}],
                             "stop_reason": self.stop_reason, "stop_sequence": None,
                             "usage": {"input_tokens": 10, "output_tokens": 5}})


@pytest.fixture
def upstream():
    u = Upstream()
    yield u
    u.stop()
