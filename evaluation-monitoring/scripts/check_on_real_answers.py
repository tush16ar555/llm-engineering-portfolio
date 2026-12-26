"""Second check of the evaluators, on real model answers instead of hand-written ones: does a flag agree
with the reference-fact check? Uses the 64 test questions for each of three releases, refusals left out."""
import json
from common import RESULTS, data, save
from evalwatch.stats import auroc, classification
cut = {k: v["threshold"] for k, v in json.loads((RESULTS / "evaluator_validation.json").read_text())["evaluators"].items()}
rows = [r for c in ("normal", "model_swap", "bad_index") for r in json.loads((RESULTS / f"scored_{c}.json").read_text()) if r["variant"] == "original" and not r["refusal"]]
bad, out = [not r["correct"] for r in rows], {}
for key, col in (("judge:qwen3-1.7b", "judge"), ("lexical_support", "lexical_support"), ("number_support", "number_support")):
    out[key] = dict(classification(bad, [r[col] < cut[key] for r in rows]), auroc=auroc(bad, [-r[col] for r in rows]))
    print(key, {k: round(v, 2) for k, v in out[key].items()})
save("evaluators_on_real_answers", out)
