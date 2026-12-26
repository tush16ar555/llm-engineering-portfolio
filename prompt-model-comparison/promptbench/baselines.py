"""Non-LLM baselines on the same test items, so the LLM numbers have a reference point."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .banking import Banking
from .billing import Billing


def main():
    banking, billing = Banking(), Billing()
    test = banking.splits["test"]

    def accuracy(predict):
        return sum(predict(r["text"]) == r["label"] for r in test) / len(test)

    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                          LogisticRegression(alpha=0.05, max_iter=2000))
    model.fit([r["text"] for r in banking.pool], [r["label"] for r in banking.pool])

    def vote(text):
        shots = banking.neighbours(text, 10)[::-1]
        return Counter(s["label"] for s in shots).most_common(1)[0][0]

    verdicts = Counter(i["verdict"] for i in billing.splits["test"])
    out = {
        "banking": {
            "logistic regression on all 9,926 pool messages": accuracy(lambda t: model.predict([t])[0]),
            "majority vote of the 10 retrieved examples": accuracy(vote),
            "label of the closest retrieved example": accuracy(lambda t: banking.neighbours(t, 1)[0]["label"]),
        },
        "retrieval_hit_rate": sum(
            r["label"] in {s["label"] for s in banking.neighbours(r["text"], 10)} for r in test) / len(test),
        "billing_always_correct_verdict": verdicts["correct"] / sum(verdicts.values()),
    }
    path = Path(__file__).resolve().parent.parent / "results" / "baselines.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
