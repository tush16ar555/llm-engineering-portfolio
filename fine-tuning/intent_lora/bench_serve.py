"""Send held-out messages one at a time to a running service and record what comes back."""
import argparse
import json
import random
import time
from pathlib import Path

import httpx

from .data import load_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="results/serve.json")
    a = ap.parse_args()
    rows = random.Random(1).sample(load_splits()["test"], a.n)
    ms, hits = [], 0
    with httpx.Client(base_url=a.url, timeout=60) as c:
        for r in rows[:5]:
            c.post("/route", json={"message": r["text"]}).raise_for_status()  # warm-up
        for r in rows:
            t = time.perf_counter()
            hits += c.post("/route", json={"message": r["text"]}).raise_for_status().json()["intent"] == r["label"]
            ms.append((time.perf_counter() - t) * 1000)
    ms.sort()
    res = {"requests": a.n, "accuracy": hits / a.n, "p50_ms": ms[a.n // 2],
           "p95_ms": ms[int(a.n * 0.95)], "concurrency": 1}
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(res)


if __name__ == "__main__":
    main()
