"""HTTP service with monitoring attached: POST /ask, GET /metrics (Prometheus), GET /alerts, GET /healthz.
The judge runs on a background thread for a sample of answers, so it does not add to the reply time.
On this CPU it shares cores with the app, so it can still slow a request that arrives while it runs."""
from __future__ import annotations
import os, queue, random, sys, threading, time
from pathlib import Path
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import generate_latest
from pydantic import BaseModel, Field
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from common import RESULTS, ROOT, load
import json
from evalwatch import evaluators as ev
from evalwatch.monitor import Monitor, PrometheusMetrics, load_rules
from evalwatch.tracing import Store, Tracer
from .assistant import Assistant

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)

def create_app(db: str, sample: float = 0.5, allow_faults: bool = False) -> FastAPI:
    api, store = FastAPI(title="Monitored billing assistant"), Store(db)
    tracer = Tracer(store, "billing-assistant")
    assistant = Assistant(load("smollm2-1.7b"), load("nomic-embed"), tracer)
    judge = load("qwen3-1.7b")
    cut = json.loads((RESULTS / "evaluator_validation.json").read_text())["evaluators"]["judge:qwen3-1.7b"]["threshold"]
    good_vectors = assistant.vectors
    reference = [dict(r, error=0) for r in json.loads((RESULTS / "scored_normal.json").read_text())]
    cfg, rules = load_rules(str(ROOT / "config/rules.yaml"))
    metrics = PrometheusMetrics()
    monitor = Monitor(reference, rules, metrics=metrics, store=store, **cfg)
    lock, jobs, rng = threading.Lock(), queue.Queue(), random.Random(0)

    def worker():
        while True:
            record, question, context, answer = jobs.get()
            if answer is not None and not record["refusal"] and rng.random() < sample:
                record["groundedness"] = int(ev.judge(judge, question, context, answer) >= cut)
                store.add_evaluation(record["trace_id"], "groundedness", record["groundedness"])
            with lock:
                monitor.observe(record)
            jobs.task_done()
    threading.Thread(target=worker, daemon=True).start()

    @api.post("/ask")
    def ask(q: Question):
        t = time.perf_counter()
        try:
            r = assistant.ask(q.question)
        except Exception as e:
            jobs.put((dict(error=1, latency_s=time.perf_counter() - t), q.question, None, None))
            raise HTTPException(502, "The model call failed") from e
        record = dict(error=0, trace_id=r["trace_id"], latency_s=r["latency_s"], input_tokens=r["input_tokens"], output_tokens=r["output_tokens"],
                      top_score=r["top_score"], refusal=int(ev.is_refusal(r["answer"])), groundedness=None,
                      retrieval_overlap=ev.lexical_support(r["context"], q.question))
        jobs.put((record, q.question, r["context"], r["answer"]))
        return dict(answer=r["answer"], sources=r["doc_ids"], trace_id=r["trace_id"])

    @api.get("/metrics")
    def prometheus():
        return Response(generate_latest(metrics.registry), media_type="text/plain; version=0.0.4")

    @api.get("/alerts")
    def alerts():
        with lock:
            return dict(requests_seen=monitor.count, open=list(monitor.open.values()), history=list(monitor.history))

    @api.get("/healthz")
    def healthz():
        return dict(status="ok")

    if allow_faults:                               # only for the demo; off unless asked for
        @api.post("/faults/{name}")
        def fault(name: str):
            if name == "break_index": assistant.break_index()
            elif name == "clear": assistant.vectors = good_vectors
            else: raise HTTPException(404)
            return dict(fault=name)
    api.state.jobs, api.state.tracer, api.state.monitor = jobs, tracer, monitor
    return api

if __name__ == "__main__":
    import uvicorn
    db = os.environ.get("TRACE_DB", str(RESULTS / "live.db"))
    uvicorn.run(create_app(db, allow_faults=os.environ.get("ALLOW_FAULTS") == "1"), host="127.0.0.1", port=8080)
