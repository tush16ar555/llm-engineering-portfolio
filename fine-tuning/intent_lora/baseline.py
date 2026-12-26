"""Classical reference point: TF-IDF + logistic regression on the same split."""
import json
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .data import load_labels, load_splits
from .evaluate import score


def main():
    s, labels = load_splits(), load_labels()
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                        LogisticRegression(C=20, max_iter=1000))
    clf.fit([r["text"] for r in s["train"]], [r["label"] for r in s["train"]])
    t = time.time()
    pred = list(clf.predict([r["text"] for r in s["test"]]))
    res = {"name": "tfidf_logreg", "messages_per_second": len(pred) / (time.time() - t),
           **score([r["label"] for r in s["test"]], pred, labels)}
    Path("results").mkdir(exist_ok=True)
    Path("results/tfidf_logreg.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
