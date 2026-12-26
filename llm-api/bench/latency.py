"""One request at a time against the real model: uncached, then the same questions cached, then streamed.

python -m bench.latency --out results/latency_real_model.json
"""

import argparse
import json
import statistics
import time
import uuid
from pathlib import Path

import httpx

from .load import NAMES

TEMPLATES = ["How much does {} owe us in total?", "Is {} behind on payments?"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--out")
    a = p.parse_args()
    run = uuid.uuid4().hex[:4]
    questions = [TEMPLATES[i % 2].format(NAMES[i]) + f" (ref {run})" for i in range(a.n)]
    c = httpx.Client(base_url=a.url, timeout=120, headers={"Authorization": "Bearer demo-tenant1-bench"})

    def ask(q: str) -> tuple[float, dict]:
        start = time.perf_counter()
        r = c.post("/v1/assist", json={"question": q}).raise_for_status()
        return (time.perf_counter() - start) * 1000, r.json()

    ask("Show me invoice INV-2611-004")  # warm-up
    cold, warm = [ask(q) for q in questions], [ask(q) for q in questions]
    assert all(d["cache"] == {"plan": "miss", "answer": "miss"} for _, d in cold)
    assert all(d["cache"] == {"plan": "hit", "answer": "hit"} for _, d in warm)
    data_ms, token_ms, done_ms = [], [], []
    for q in questions[: a.n // 2]:
        start, seen = time.perf_counter(), {}
        with c.stream("POST", "/v1/assist/stream", json={"question": q + " again"}) as r:
            for line in r.iter_lines():
                if line.startswith("event: "):
                    seen.setdefault(line[7:], (time.perf_counter() - start) * 1000)
        data_ms.append(seen["data"])
        token_ms.append(seen["delta"])
        done_ms.append(seen["done"])

    def mid(values) -> float:
        return round(statistics.median(values), 1)
    out = {"model": cold[0][1]["model"], "simulated": cold[0][1]["simulated"], "n": a.n,
           "uncached": {"median_ms": mid(t for t, _ in cold), "max_ms": round(max(t for t, _ in cold), 1),
                        "median_plan_ms": mid(d["timings_ms"]["plan"] for _, d in cold),
                        "median_backend_ms": mid(d["timings_ms"]["backend"] for _, d in cold),
                        "median_answer_ms": mid(d["timings_ms"]["answer"] for _, d in cold),
                        "median_tokens": mid(d["tokens"] for _, d in cold)},
           "cached": {"median_ms": mid(t for t, _ in warm), "max_ms": round(max(t for t, _ in warm), 1)},
           "streamed": {"n": len(done_ms), "median_ms_to_figures": mid(data_ms),
                        "median_ms_to_first_word": mid(token_ms), "median_ms_to_end": mid(done_ms)}}
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
