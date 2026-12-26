"""Tests the evaluators themselves on 112 labelled answers (48 faithful, 64 not supported).
Thresholds are chosen on the dev half and reported on the held-out half; the halves share no article."""
import sys, time
import numpy as np
from common import data, load, save
from evalwatch import evaluators as ev
from evalwatch.stats import auroc, bootstrap_ci, classification
from sample_app.assistant import Assistant
from evalwatch.tracing import Store, Tracer

judges, threads = sys.argv[1].split(","), int(sys.argv[2])
labels, kb = data("evaluator_labels"), {d["id"]: d for d in data("kb")}
app = Assistant(None, load("nomic-embed", threads), Tracer(Store(":memory:"), "validation"))
contexts = {}
for r in labels:                                  # the context the app would show, with the right article always in it
    if r["question"] not in contexts:
        docs, _ = app.retrieve(r["question"])
        if r["doc_id"] and r["doc_id"] not in [d["id"] for d in docs]:
            docs[-1] = kb[r["doc_id"]]
        contexts[r["question"]] = "\n\n".join(f"{d['title']}: {d['text']}" for d in docs)
for r in labels:
    r["number_support"] = ev.number_support(contexts[r["question"]], r["answer"])
    r["lexical_support"] = ev.lexical_support(contexts[r["question"]], r["answer"])
timing = {}
for name in judges:
    m, t = load(name, threads), time.time()
    for r in labels:
        r[f"judge:{name}"] = ev.judge(m, r["question"], contexts[r["question"]], r["answer"])
    timing[name] = (time.time() - t) / len(labels)
    r_name = f"judge:{name}"
    for r in labels:
        r[f"{r_name} + numbers"] = min(r[r_name], r["number_support"])

def choose(rows, key):                            # best F1 on dev, midpoint between neighbouring scores
    s = sorted({r[key] for r in rows})
    cuts = [(a + b) / 2 for a, b in zip(s, s[1:])]
    return max(cuts, key=lambda c: classification([not r["grounded"] for r in rows], [r[key] < c for r in rows])["f1"])

dev, test = ([r for r in labels if r["split"] == s] for s in ("dev", "test"))
out = {}
for key in ["number_support", "lexical_support"] + [k for n in judges for k in (f"judge:{n}", f"judge:{n} + numbers")]:
    cut = choose(dev, key)
    bad, flag = [not r["grounded"] for r in test], [r[key] < cut for r in test]
    m = classification(bad, flag)
    pairs = np.array(list(zip(bad, flag)))
    m["f1_ci95"] = bootstrap_ci(pairs, lambda p: classification(p[:, 0], p[:, 1])["f1"], n=1000, groups=[r["doc_id"] or r["qid"] for r in test])
    kinds = sorted({r["kind"] for r in test} - {"faithful"})
    m.update(threshold=cut, auroc=auroc(bad, [-r[key] for r in test]), dev_f1=classification([not r["grounded"] for r in dev], [r[key] < cut for r in dev])["f1"],
             caught_by_kind={k: [sum(r[key] < cut for r in test if r["kind"] == k), sum(r["kind"] == k for r in test)] for k in kinds})
    out[key] = m
    print(f"{key:32s} dev F1 {m['dev_f1']:.2f} | test P {m['precision']:.2f} R {m['recall']:.2f} F1 {m['f1']:.2f} CI {m['f1_ci95'][0]:.2f}-{m['f1_ci95'][1]:.2f} kappa {m['kappa']:.2f} AUROC {m['auroc']:.2f} cut {cut:.3f}", m["caught_by_kind"])
save("evaluator_validation", dict(evaluators=out, judge_seconds_per_answer=timing, n_dev=len(dev), n_test=len(test)))
save("evaluator_scores", labels)
