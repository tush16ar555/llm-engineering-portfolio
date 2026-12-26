"""Adds evaluator scores to the recorded responses. Correctness needs the reference facts, so it is
offline only; everything else is computed from the question, the retrieved text and the answer."""
import sys, time
import json
from common import RESULTS, data, load, save
from evalwatch import evaluators as ev
from evalwatch.tracing import Store

judge_name, threads, conditions = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
model = load(judge_name, threads)
CUT = json.loads((RESULTS / "evaluator_validation.json").read_text())["evaluators"][f"judge:{judge_name}"]["threshold"]   # chosen on dev labels
golden = {g["id"]: g for g in data("golden")}
for c in conditions:
    rows, t = json.loads((RESULTS / f"responses_{c}.json").read_text()), time.time()
    store = Store(str(RESULTS / f"traces_{c}.db"))
    for r in rows:
        g = golden.get(r["id"])
        r["refusal"] = int(ev.is_refusal(r["answer"]))
        r["number_support"] = ev.number_support(r["context"], r["answer"])
        r["retrieval_overlap"] = ev.lexical_support(r["context"], r["question"])
        r["judge"] = ev.judge(model, r["question"], r["context"], r["answer"])
        r["lexical_support"] = ev.lexical_support(r["context"], r["answer"])
        r["groundedness"] = None if r["refusal"] else int(r["judge"] >= CUT)                 # a refusal makes no claim to check
        r["group"] = g["doc_id"] or r["id"] if g else r["id"]
        if g:
            r["correct"] = int(ev.fact_match(r["answer"], g["facts"])) if g["answerable"] else r["refusal"]
            rank = ev.retrieval_rank(r["doc_ids"], g["doc_id"]) if g["answerable"] else None
            if g["answerable"]:
                r["retrieved"], r["reciprocal_rank"] = int(rank is not None), 1 / rank if rank else 0.0
        for k in ("groundedness", "refusal", "number_support", "retrieval_overlap", "correct"):
            if r.get(k) is not None:
                store.add_evaluation(r["trace_id"], k, r[k])
    save(f"scored_{c}", rows)
    print(c, len(rows), round((time.time() - t) / len(rows), 2), "s per answer")
