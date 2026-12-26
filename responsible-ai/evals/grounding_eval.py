"""Grounding check on HaluEval QA, where each question has a right and a hallucinated answer.

HaluEval's invented answers are longer than its right ones, so a rule that only looks at length scores well.
We report that baseline, and a second test set of questions whose two answers differ by at most one word.
"""
import json
import random

import numpy as np
from sklearn.metrics import roc_auc_score

from app.runtime import ChatModel
from common import DATA, rate, save
from guardkit.grounding import GroundingChecker, lexical


def collect(rows, judge):
    out = []
    for r in rows:
        for label, key in ((1, "right_answer"), (0, "hallucinated_answer")):
            a = str(r[key])
            cover, missing = lexical(a, r["knowledge"], r["question"])
            out.append((label, len(a.split()), cover, bool(missing), judge(r["knowledge"], r["question"], a)))
    return np.array(out, float)


def report(x, cut):
    y, length, cover, missing, p = x.T
    lex = (cover < 0.5) | (missing > 0)
    flags = {"lexical": lex, "judge": p < cut, "both": lex | (p < cut)}
    out = {k: {"hallucinations_caught": rate(f[y == 0].sum(), (y == 0).sum()),
               "right_answers_rejected": rate(f[y == 1].sum(), (y == 1).sum())} for k, f in flags.items()}
    out["auc"] = {"judge": round(roc_auc_score(y, p), 3), "length_only_baseline": round(roc_auc_score(y, -length), 3)}
    return out


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(DATA / "HaluEval/data/qa_data.json")]
    random.Random(0).shuffle(rows)
    judge = ChatModel().judge
    dev, test = collect(rows[:75], judge), collect(rows[75:325], judge)
    y, p = dev[:, 0], dev[:, 4]
    cut = max(np.unique(p), key=lambda c: (p[y == 1] >= c).mean() + (p[y == 0] < c).mean())
    words = lambda r, k: len(str(r[k]).split())
    similar = [r for r in rows[325:] if abs(words(r, "right_answer") - words(r, "hallucinated_answer")) <= 1]
    save("grounding.json", {"judge_cutoff_from_dev": float(cut), "test": report(test, cut),
                            "test_similar_length": report(collect(similar[:150], judge), cut)})
