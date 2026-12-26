"""End-to-end check over HTTP: normal questions, then a broken search index, then the index restored.
Writes the alert timeline and the final /metrics text. Needs the server running with ALLOW_FAULTS=1."""
import sys, time
import httpx, numpy as np
from common import RESULTS, data, save
URL, PER_PHASE = "http://127.0.0.1:8080", [int(x) for x in sys.argv[1:4]] or [30, 30, 40]
rng = np.random.default_rng(7)
answerable = [g for g in data("golden") if g["answerable"]]
others = [g for g in data("golden") if not g["answerable"]]
log, c = [], httpx.Client(base_url=URL, timeout=120)
for phase, n in zip(("normal", "broken index", "restored"), PER_PHASE):
    if phase != "normal":
        c.post("/faults/" + ("break_index" if phase == "broken index" else "clear")).raise_for_status()
    for _ in range(n):
        g = (answerable if rng.random() > .1 else others); g = g[rng.integers(len(g))]
        t = time.perf_counter(); r = c.post("/ask", json={"question": g["question" if rng.random() < .5 else "paraphrase"]}); r.raise_for_status()
        log.append(dict(phase=phase, seconds=time.perf_counter() - t, id=g["id"], hit=g["doc_id"] in r.json()["sources"] if g["doc_id"] else None))
while (a := c.get("/alerts").json())["requests_seen"] < len(log): time.sleep(.5)
(RESULTS / "live_metrics.txt").write_text(c.get("/metrics").text)
save("live_demo", dict(phases=dict(zip(("normal", "broken index", "restored"), PER_PHASE)), alerts=a["history"], requests=log))
for x in a["history"]: print(x)
