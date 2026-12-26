"""Score a model on the held-out test set and save every prediction."""
import argparse
import json
import random
import time
from pathlib import Path

from .data import DATA, load_labels, load_splits
from .modeling import BASE, autocast, load_model, load_tokenizer, size_mb
from .predict import predict


def macro_f1(gold, pred, labels):
    f = []
    for c in labels:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        denom = sum(g == c for g in gold) + sum(p == c for p in pred)
        f.append(2 * tp / denom if denom else 0.0)
    return sum(f) / len(f)


def bootstrap_ci(hits, n=2000, seed=0):
    rng = random.Random(seed)
    k = len(hits)
    s = sorted(sum(rng.choices(hits, k=k)) / k for _ in range(n))
    return [s[int(0.025 * n)], s[int(0.975 * n) - 1]]


def score(gold, pred, labels):
    hits = [int(g == p) for g, p in zip(gold, pred)]
    valid = set(labels)
    return {"n": len(gold), "accuracy": sum(hits) / len(hits), "accuracy_ci95": bootstrap_ci(hits),
            "macro_f1": macro_f1(gold, pred, labels),
            "valid_label_rate": sum(p in valid for p in pred) / len(pred)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--adapter")
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--prompt", choices=["short", "list"], default="short")
    ap.add_argument("--free", action="store_true", help="no constraint on the output")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--results", default="results")
    a = ap.parse_args(argv)
    labels, test = load_labels(a.data), load_splits(a.data)["test"]
    if a.limit:
        test = random.Random(0).sample(test, a.limit)
    tok = load_tokenizer(a.adapter or a.model)
    model = load_model(a.model, a.four_bit, a.adapter)
    t = time.time()
    with autocast():
        pred = predict(model, tok, [r["text"] for r in test], labels, a.prompt,
                       not a.free, a.batch_size)
    sec = time.time() - t
    gold = [r["label"] for r in test]
    res = {"name": a.name, "prompt": a.prompt, "constrained": not a.free,
           "four_bit": a.four_bit, "weights_mb": size_mb(model),
           "messages_per_second": len(test) / sec, **score(gold, pred, labels)}
    out = Path(a.results); out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(res, indent=2))
    with open(out / f"{a.name}.predictions.jsonl", "w") as f:
        for r, p in zip(test, pred):
            f.write(json.dumps({**r, "prediction": p}) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
