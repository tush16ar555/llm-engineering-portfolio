"""Closed-loop load test of llama-server configurations.

usage: python loadtest.py configs.json --only stock,final --repeats 2 --out results/load.jsonl
Each (config, repeat) gets a fresh server, so no cache survives from one run to the next.
"""
import argparse
import http.client
import json
import os
import queue
import threading
import time

import metrics
import server
import workload


def stream_chat(port, question, max_tokens):
    body = json.dumps({"messages": workload.messages(question), "max_tokens": max_tokens, "temperature": 0,
                       "stream": True, "stream_options": {"include_usage": True}})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    start = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:300]!r}")
    first = end = usage = timings = None
    text = []
    for raw in resp:
        if not raw.startswith(b"data: ") or raw.strip() == b"data: [DONE]":
            continue
        event = json.loads(raw[6:])
        usage, timings = event.get("usage") or usage, event.get("timings") or timings
        for choice in event.get("choices", []):
            piece = choice["delta"].get("content")
            if piece:
                end = time.perf_counter()
                first = first or end
                text.append(piece)
    conn.close()
    if first is None or usage is None:
        raise RuntimeError("stream ended without content or usage")
    return {"start": start, "first": first, "end": end, "output_tokens": usage["completion_tokens"],
            "prompt_tokens": usage["prompt_tokens"], "timings": timings, "text": "".join(text)}


def run_level(port, questions, concurrency, max_tokens):
    todo, done, errors = queue.SimpleQueue(), [], []
    for q in questions:
        todo.put(q)

    def worker():
        while True:
            try:
                q = todo.get_nowait()
            except queue.Empty:
                return
            try:
                done.append(stream_chat(port, q, max_tokens))
            except Exception as e:  # recorded and re-raised below, a failed request voids the run
                errors.append(e)
                return

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    if errors:
        raise errors[0]
    return done, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs")
    ap.add_argument("--only", help="comma-separated config names")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--first-repeat", type=int, default=0)
    ap.add_argument("--levels", default="1:6,8:24", help="concurrency:requests pairs")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.configs) as f:
        configs = json.load(f)
    names = a.only.split(",") if a.only else list(configs)
    levels = [tuple(map(int, x.split(":"))) for x in a.levels.split(",")]
    os.makedirs("logs", exist_ok=True)
    # Repeats are the outer loop so slow drift of a shared machine spreads over all configs.
    for rep in range(a.first_repeat, a.first_repeat + a.repeats):
        for name in names:
            c = configs[name]
            with server.running(c["binary"], c["args"], a.port, f"logs/{name}-{rep}.log") as proc:
                # Every config gets one warm-up question. "prewarm": N instead sends N at once, so that
                # all N slots hold the shared system prompt before traffic arrives.
                run_level(a.port, ["Do you sell maps?"] * c.get("prewarm", 1), c.get("prewarm", 1), 8)
                pool = workload.questions(sum(n for _, n in levels), seed=rep)
                for concurrency, n in levels:
                    batch, pool = pool[:n], pool[n:]
                    done, wall = run_level(a.port, batch, concurrency, a.max_tokens)
                    row = {"config": name, "repeat": rep, "concurrency": concurrency,
                           "prompt_tokens_mean": sum(r["prompt_tokens"] for r in done) / len(done),
                           **metrics.summarize(done, wall), **server.memory_mib(proc.pid)}
                    drafted = sum((r["timings"] or {}).get("draft_n", 0) for r in done)
                    if drafted:
                        row["draft_acceptance"] = sum(r["timings"].get("draft_n_accepted", 0) for r in done) / drafted
                    with open(a.out, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(f"{name:14} r{rep} c{concurrency}: {row['output_tok_s']:6.1f} tok/s  "
                          f"ttft p50 {row['ttft_p50_s']:.2f}s p95 {row['ttft_p95_s']:.2f}s  "
                          f"tpot {row['tpot_p50_ms']:.0f}ms  rss {row['peak_rss_mib']:.0f}MiB", flush=True)


if __name__ == "__main__":
    main()
