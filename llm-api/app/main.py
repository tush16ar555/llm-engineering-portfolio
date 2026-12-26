import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated

import psycopg
import redis.asyncio as aioredis
import redis.exceptions
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from psycopg_pool import PoolTimeout
from pydantic import BaseModel, Field, StringConstraints

from . import jobs
from .assistant import Assistant, NotAllowed, PlanError, Result
from .config import Settings
from .db import Database
from .limits import Limits
from .metrics import REQUEST_SECONDS, REQUESTS
from .providers import AllProvidersFailed, Overloaded, build_router

log = logging.getLogger("api")
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]
KEY_CACHE_S = 30


class AskBody(BaseModel):
    question: Question


class JobBody(BaseModel):
    questions: list[Question] = Field(min_length=1, max_length=100)


class AskReply(BaseModel):
    request_id: str
    answer: str
    answer_source: str
    tool: str
    arguments: dict
    data: dict | None
    pending_action: dict | None
    provider: str | None
    model: str | None
    simulated: bool
    tokens: int
    cache: dict
    timings_ms: dict


class Caller(BaseModel):
    id: int
    tenant_id: int
    scopes: list[str]
    rpm: int


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.db = Database(s.database_url, s.db_pool_size)
        app.state.redis = aioredis.from_url(s.redis_url)
        app.state.router = build_router(s)
        await app.state.db.open()
        app.state.assistant = Assistant(app.state.db, app.state.redis, app.state.router, s)
        app.state.limits = Limits(app.state.redis, s.daily_token_quota)
        app.state.keys = {}
        yield
        await app.state.router.close()
        await app.state.redis.aclose()
        await app.state.db.close()

    app = FastAPI(title="Billing assistant API", version="1.0.0", lifespan=lifespan,
                  description="Connects language models to a (synthetic) billing system of record.")

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request.state.id = uuid.uuid4().hex
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request.state.id
            return response
        finally:
            route = getattr(request.scope.get("route"), "path", "unmatched")
            REQUESTS.labels(route, status).inc()
            REQUEST_SECONDS.labels(route).observe(time.perf_counter() - start)

    def problem(status: int, code: str, message: str, retry_after: int | None = None) -> JSONResponse:
        headers = {"Retry-After": str(retry_after)} if retry_after else None
        return JSONResponse({"error": {"code": code, "message": message}}, status, headers)

    ERRORS = {
        Overloaded: (503, "overloaded", "All model slots are busy. Try again shortly.", 5),
        AllProvidersFailed: (503, "model_unavailable", "No model provider is available.", 10),
        PlanError: (502, "model_output_invalid", "The model's reply was unusable. Rephrase the question.", None),
        NotAllowed: (403, "forbidden", "This API key cannot make changes.", None),
        jobs.IdempotencyConflict: (409, "idempotency_conflict",
                                   "This Idempotency-Key was used with a different request.", None),
        PoolTimeout: (503, "backend_unavailable", "The billing backend is unavailable.", 5),
        psycopg.OperationalError: (503, "backend_unavailable", "The billing backend is unavailable.", 5),
        redis.exceptions.ConnectionError: (503, "backend_unavailable", "A dependency is unavailable.", 5),
    }

    def describe(e: Exception):
        return next(ERRORS[t] for t in type(e).__mro__ if t in ERRORS)

    for exc in ERRORS:
        @app.exception_handler(exc)
        async def handle(request: Request, e: Exception):
            log.warning("request %s: %s: %s", request.state.id, type(e).__name__, e)
            return problem(*describe(e))

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, e: HTTPException):
        body = e.detail if isinstance(e.detail, dict) else {"code": "error", "message": e.detail}
        return JSONResponse({"error": body}, e.status_code, e.headers)

    bearer = HTTPBearer(auto_error=False)

    async def caller(request: Request, cred: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> Caller:
        st = request.app.state
        token = cred.credentials if cred else ""
        hit = st.keys.get(token)
        if not hit or hit[0] < time.monotonic():
            row = await st.db.find_key(token) if token else None
            if row is None:
                st.keys.pop(token, None)
                raise HTTPException(401, {"code": "unauthorized", "message": "Missing or unknown API key."},
                                    {"WWW-Authenticate": "Bearer"})
            hit = st.keys[token] = (time.monotonic() + KEY_CACHE_S, Caller(**row))
        who = hit[1]
        if wait := await st.limits.wait_ms(who.id, who.rpm):
            raise HTTPException(429, {"code": "rate_limited", "message": "Request rate exceeded."},
                                {"Retry-After": str(-(-wait // 1000))})
        return who

    async def llm_caller(request: Request, who: Annotated[Caller, Depends(caller)]) -> Caller:
        if await request.app.state.limits.over_quota(who.tenant_id):
            raise HTTPException(429, {"code": "quota_exceeded", "message": "Daily token quota used up."})
        return who

    Who, LlmWho = Annotated[Caller, Depends(caller)], Annotated[Caller, Depends(llm_caller)]

    async def record(request: Request, who: Caller, start: float, outcome: str, res: Result | None = None) -> None:
        st = request.app.state
        if res:
            await st.limits.spend(who.tenant_id, res.tokens)
        await st.db.audit(request.state.id, who.tenant_id, who.id, outcome,
                          int((time.perf_counter() - start) * 1000), res and res.tool, res and res.arguments,
                          res and res.provider, res.tokens if res else 0)

    @app.post("/v1/assist")
    async def assist(body: AskBody, request: Request, who: LlmWho) -> AskReply:
        start = time.perf_counter()
        try:
            res = await request.app.state.assistant.ask(who.tenant_id, who.scopes, body.question)
        except (Overloaded, AllProvidersFailed, PlanError, NotAllowed) as e:
            await record(request, who, start, describe(e)[1])
            raise
        res.timings_ms["total"] = round((time.perf_counter() - start) * 1000, 1)
        await record(request, who, start, "ok", res)
        return AskReply(request_id=request.state.id, **asdict(res))

    @app.post("/v1/assist/stream")
    async def assist_stream(body: AskBody, request: Request, who: LlmWho) -> StreamingResponse:
        """Server-sent events: data, delta..., done. Failures before the first event are normal HTTP errors."""
        start = time.perf_counter()
        events = request.app.state.assistant.ask_stream(who.tenant_id, who.scopes, body.question)
        try:
            first = await anext(events)
        except (Overloaded, AllProvidersFailed, PlanError, NotAllowed) as e:
            await record(request, who, start, describe(e)[1])
            raise

        def frame(kind: str, value) -> str:
            if isinstance(value, Result):
                value = {"request_id": request.state.id, **asdict(value)}
            else:
                value = {"text": value}
            return f"event: {kind}\ndata: {json.dumps(value)}\n\n"

        async def body_iter():
            res, outcome = first[1], "client_disconnected"
            try:
                yield frame(*first)
                async for kind, value in events:
                    yield frame(kind, value)
                outcome = "ok"
            finally:
                await events.aclose()
                await record(request, who, start, outcome, res)

        return StreamingResponse(body_iter(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/v1/actions/{action_id}/confirm")
    async def confirm(action_id: uuid.UUID, request: Request, who: Who) -> dict:
        """Carries out a proposed change. Confirming twice returns the first result."""
        if "write" not in who.scopes:
            raise NotAllowed
        start = time.perf_counter()
        async with request.app.state.db.tenant(who.tenant_id) as conn:
            row = await (await conn.execute(
                """SELECT arguments, status, result, expires_at < now() AS expired FROM gateway.actions
                   WHERE id = %s AND tenant_id = %s FOR UPDATE""", (action_id, who.tenant_id))).fetchone()
            if row is None:
                raise HTTPException(404, {"code": "not_found", "message": "No such action."})
            if row["status"] == "executed":
                return {"status": "executed", "repeated": True, "result": row["result"]}
            if row["expired"]:
                raise HTTPException(410, {"code": "expired", "message": "This proposal has expired."})
            a = row["arguments"]
            new = await (await conn.execute(
                """INSERT INTO billing.service_requests (tenant_id, customer_id, category, summary)
                   VALUES (%s,%s,%s,%s) RETURNING id""",
                (who.tenant_id, a["customer_id"], a["category"], a["summary"]))).fetchone()
            result = {"service_request_id": new["id"], "customer": a["customer"]}
            await conn.execute("UPDATE gateway.actions SET status = 'executed', result = %s WHERE id = %s",
                               (json.dumps(result), action_id))
        await request.app.state.db.audit(request.state.id, who.tenant_id, who.id, "action_executed",
                                         int((time.perf_counter() - start) * 1000), "open_service_request", a)
        return {"status": "executed", "repeated": False, "result": result}

    @app.post("/v1/jobs", status_code=202)
    async def create_job(body: JobBody, request: Request, response: Response, who: LlmWho,
                         idempotency_key: Annotated[str | None, Header(max_length=200)] = None) -> dict:
        job_id, created = await jobs.create(request.app.state.db, who.tenant_id, body.questions, idempotency_key)
        response.headers["Location"] = f"/v1/jobs/{job_id}"
        return {"id": job_id, "created": created}

    @app.get("/v1/jobs/{job_id}")
    async def get_job(job_id: uuid.UUID, request: Request, who: Who) -> dict:
        job = await jobs.get(request.app.state.db, who.tenant_id, job_id)
        if job is None:
            raise HTTPException(404, {"code": "not_found", "message": "No such job."})
        return job

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request) -> dict:
        async with request.app.state.db.pool.connection() as conn:
            await conn.execute("SELECT 1")
        await request.app.state.redis.ping()
        return {"status": "ready"}

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
