"""Runs the sample application under one condition and records every response.
  normal      64 test questions, 48 paraphrases      model_swap  the same, on a much smaller model
  bad_index   the 64 test questions                  off_topic   16 questions unrelated to billing
  verbose     32 paraphrases with a prompt that asks for long answers"""
import json, sys, time
from common import MODELS, RESULTS, data, load, save
from evalwatch.tracing import Store, Tracer
from sample_app.assistant import VERBOSE, Assistant

condition, threads = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
golden = data("golden")
answerable = [g for g in golden if g["answerable"]]
items = [(g["id"], "original", g["question"]) for g in golden] + [(g["id"], "paraphrase", g["paraphrase"]) for g in answerable]
if condition == "bad_index":
    items = [i for i in items if i[1] == "original"]
elif condition == "verbose":
    items = [i for i in items if i[1] == "paraphrase"][:32]
elif condition == "off_topic":
    items = [(f"off-{n}", "off_topic", q) for n, q in enumerate(data("off_topic"))]
RESULTS.mkdir(exist_ok=True)
db = RESULTS / f"traces_{condition}.db"
for p in RESULTS.glob(db.name + "*"):
    p.unlink()
tracer = Tracer(Store(str(db)), "billing-assistant")
app = Assistant(load("smollm2-360m" if condition == "model_swap" else "smollm2-1.7b", threads), load("nomic-embed", threads), tracer,
                **(dict(system=VERBOSE, max_tokens=200) if condition == "verbose" else {}))
if condition == "bad_index":
    app.break_index()
app.ask("warm up")
rows, t = [], time.time()
for id, variant, q in items:
    rows.append(dict(id=id, variant=variant, **app.ask(q)))
tracer.flush()
save(f"responses_{condition}", rows)
print(condition, len(rows), "responses", round(time.time() - t), "s")
