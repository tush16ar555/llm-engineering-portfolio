"""Open-loop load: requests arrive at a fixed rate whether or not earlier ones have finished.

python -m bench.load --rate 60 --seconds 20 [--distinct N] [--out file]
--distinct N cycles through N questions, so repeats can be served from cache. Default: all distinct.
"""

import argparse
import asyncio
import collections
import json
import statistics
import time
import uuid
from pathlib import Path

import httpx

NAMES = ["Kestrel Foods", "Hartwell Logistics", "Dunmore Foods", "Ironvale Logistics", "Pinecrest Foods",
         "Oakhurst Logistics", "Larkfield Foods", "Silverbrook Logistics", "Thornbury Foods", "Ravenscar Logistics"]


def summary(ms: list[float]) -> dict | None:
    if not ms:
        return None
    ms = sorted(ms)
    return {"n": len(ms), "p50_ms": round(statistics.median(ms), 1),
            "p95_ms": round(ms[min(len(ms) - 1, int(len(ms) * 0.95))], 1), "max_ms": round(ms[-1], 1)}


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--rate", type=float, required=True)
    p.add_argument("--seconds", type=float, required=True)
    p.add_argument("--distinct", type=int, default=0)
    p.add_argument("--out")
    a = p.parse_args()
    run, rows = uuid.uuid4().hex[:6], []

    async def one(i: int) -> None:
        k = i % a.distinct if a.distinct else i
        q = f"How much is outstanding for {NAMES[k % len(NAMES)]} - ref {run}.{k}"
        start = time.perf_counter()
        try:
            r = await client.post("/v1/assist", json={"question": q})
            body = r.json() if "json" in r.headers.get("content-type", "") else {"error": {"code": "from gateway"}}
            code = str(r.status_code) if r.status_code == 200 else f"{r.status_code} {body['error']['code']}"
            rows.append((start - t0, code, (time.perf_counter() - start) * 1000, body.get("provider"), body.get("cache")))
        except (httpx.HTTPError, ValueError, KeyError) as e:
            rows.append((start - t0, type(e).__name__, (time.perf_counter() - start) * 1000, None, None))

    limits = httpx.Limits(max_connections=2000, max_keepalive_connections=200)
    async with httpx.AsyncClient(base_url=a.url, timeout=120, limits=limits, trust_env=False,
                                 headers={"Authorization": "Bearer demo-tenant1-bench"}) as client:
        t0, tasks = time.perf_counter(), []
        for i in range(int(a.rate * a.seconds)):
            await asyncio.sleep(max(0, t0 + i / a.rate - time.perf_counter()))
            tasks.append(asyncio.create_task(one(i)))
        await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - t0
    ok = [r for r in rows if r[1] == "200"]
    hits = [r for r in ok if r[4] == {"plan": "hit", "answer": "hit"}]
    out = {"offered_rps": a.rate, "seconds": a.seconds, "sent": len(rows),
           "outcomes": collections.Counter(r[1] for r in rows), "providers": collections.Counter(r[3] for r in ok),
           "completed_rps": round(len(ok) / elapsed, 2), "ok": summary([r[2] for r in ok]),
           "ok_from_cache": summary([r[2] for r in hits]),
           "ok_using_model": summary([r[2] for r in ok if r not in hits]),
           "not_ok": summary([r[2] for r in rows if r[1] != "200"])}
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
