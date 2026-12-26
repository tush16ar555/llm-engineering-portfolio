"""Offline evaluation on the 64 test questions, then the release gate for three candidate releases.
Exits non-zero when --candidate is given and is blocked, so it can stop a CI pipeline."""
import argparse, json, sys
import numpy as np
from common import RESULTS, save
from evalwatch.gate import compare
from evalwatch.stats import bootstrap_ci

RULES = {"correct": {"max_drop": .05}, "retrieved": {"max_drop": .05}, "groundedness": {"max_drop": .05}}
def load(c): return [r for r in json.loads((RESULTS / f"scored_{c}.json").read_text()) if r["variant"] == "original"]
def summary(rows):
    ans, un = [r for r in rows if "retrieved" in r], [r for r in rows if "retrieved" not in r]
    m = lambda rs, k: float(np.mean([r[k] for r in rs if r.get(k) is not None]))
    return dict(n=len(rows), correct=m(rows, "correct"), correct_ci95=bootstrap_ci([r["correct"] for r in rows], groups=[r["group"] for r in rows]),
                correct_answerable=m(ans, "correct"), declined_unanswerable=m(un, "correct"), retrieval_hit_at_3=m(ans, "retrieved"),
                mrr=m(ans, "reciprocal_rank"), mean_groundedness=m(rows, "groundedness"),
                latency_p50_s=float(np.percentile([r["latency_s"] for r in rows], 50)), latency_p95_s=float(np.percentile([r["latency_s"] for r in rows], 95)),
                output_tokens=m(rows, "output_tokens"))

a = argparse.ArgumentParser(); a.add_argument("--candidate"); args = a.parse_args()
base, out = load("normal"), {}
candidates = [args.candidate] if args.candidate else ["model_swap", "bad_index"]
out["normal"] = dict(summary=summary(base))
for c in candidates:
    rows = load(c)
    out[c] = dict(summary=summary(rows), gate=compare(base, rows, RULES))
print(json.dumps(out, indent=1))
if args.candidate:
    sys.exit(0 if out[args.candidate]["gate"]["passed"] else 1)
save("release_evaluation", out)
