"""Cost of the instrumentation itself: the same three spans the app creates, with nothing inside them."""
import tempfile, time
import numpy as np
from common import data, save
from evalwatch import evaluators as ev
from evalwatch.monitor import Monitor, load_rules
from evalwatch.tracing import Store, Tracer
from common import ROOT, RESULTS
import json
with tempfile.TemporaryDirectory() as d:
    tr = Tracer(Store(d + "/t.db"), "x"); t = []
    for _ in range(3000):
        a = time.perf_counter()
        with tr.span("chat.request"):
            with tr.span("retrieval", retrieval__k=3) as s: tr.set(s, retrieval__document_ids=["a", "b", "c"], retrieval__top_score=.5)
            with tr.span("chat", gen_ai__request__model="m") as s: tr.set(s, gen_ai__usage__input_tokens=300, gen_ai__usage__output_tokens=20)
        t.append(time.perf_counter() - a)
    tr.flush()
ref = [dict(r, error=0) for r in json.loads((RESULTS / "scored_normal.json").read_text())]
cfg, rules = load_rules(str(ROOT / "config/rules.yaml")); m = Monitor(ref, rules, **cfg); u = []
for i in range(3000):
    a = time.perf_counter(); m.observe(ref[i % len(ref)]); u.append(time.perf_counter() - a)
out = dict(tracing_ms_median=float(np.median(t) * 1e3), tracing_ms_p99=float(np.percentile(t, 99) * 1e3), monitor_ms_mean=float(np.mean(u) * 1e3))
print(out); save("overhead", out)
