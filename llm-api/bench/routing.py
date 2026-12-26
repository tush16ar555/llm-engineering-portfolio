"""Real-model check: does each question reach the right tool with the right arguments, and is the
answer's text accepted by the number check? Talks to a running API; uses a fresh cache.

python -m bench.routing --split test_2 --out results/routing.json
"""

import argparse
import asyncio
import json
from pathlib import Path

import httpx

KEY = {"Authorization": "Bearer demo-tenant1-full"}


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--split", default="test_2")
    p.add_argument("--out")
    p.add_argument("--only", help="run just the misses recorded in this earlier results file")
    a = p.parse_args()
    cases = json.loads(Path(__file__).with_name("questions.json").read_text())[a.split]
    if a.only:
        missed = {r["question"] for r in json.loads(Path(a.only).read_text())["rows"] if not r["call_ok"]}
        cases = [c for c in cases if c[0] in missed]
    gate, rows = asyncio.Semaphore(2), []

    async def one(question: str, want: dict) -> None:
        async with gate:
            r = await client.post("/v1/assist", json={"question": question})
        d = r.json()
        got = {"tool": d.get("tool"), **d.get("arguments", {})}
        rows.append({"question": question, "expected": want, "got": got, "http": r.status_code,
                     "tool_ok": got["tool"] == want["tool"],
                     "call_ok": all(str(got.get(k, "")).lower() == str(v).lower() for k, v in want.items()),
                     "data_status": (d.get("data") or {}).get("status"), "answer": d.get("answer"),
                     "answer_source": d.get("answer_source"), "model": d.get("model"),
                     "simulated": d.get("simulated"), "cache": d.get("cache"), "timings_ms": d.get("timings_ms")})

    async with httpx.AsyncClient(base_url=a.url, headers=KEY, timeout=120) as client:
        await asyncio.gather(*(one(q, w) for q, w in cases))
    phrased = [r for r in rows if (r["cache"] or {}).get("answer") == "miss"]
    out = {"split": a.split, "model": sorted({str(r["model"]) for r in rows}),
           "simulated": any(r["simulated"] for r in rows), "n": len(rows),
           "tool_correct": sum(r["tool_ok"] for r in rows), "tool_and_arguments_correct": sum(r["call_ok"] for r in rows),
           "answers_phrased_by_model": len(phrased),
           "answers_passing_number_check": sum(r["answer_source"] == "model" for r in phrased),
           "rows": rows}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    for r in rows:
        if not r["call_ok"]:
            print("MISS", r["question"], "| got", r["got"])


if __name__ == "__main__":
    asyncio.run(main())
