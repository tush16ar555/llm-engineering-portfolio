"""Collect results/*.json into a table, and list what the best model still confuses."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

ORDER = ["base_short", "base_list_free", "base_list", "tfidf_logreg",
         "lora_free", "lora", "lora_on_4bit", "qlora"]


def rows(path):
    return [json.loads(x) for x in open(path)]


def paired_diff(a, b, n=2000, seed=0):
    """Bootstrap 95% interval for accuracy(b) - accuracy(a) on the same messages."""
    d = [int(y["prediction"] == y["label"]) - int(x["prediction"] == x["label"])
         for x, y in zip(a, b)]
    rng = random.Random(seed)
    s = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n))
    return sum(d) / len(d), s[int(0.025 * n)], s[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    r = Path(ap.parse_args().results)
    print("| run | accuracy | 95% CI | macro F1 | valid labels | weights MB | messages/s |")
    print("|---|---|---|---|---|---|---|")
    for name in ORDER:
        if (r / f"{name}.json").exists():
            x = json.loads((r / f"{name}.json").read_text())
            lo, hi = x["accuracy_ci95"]
            mb = f"{x['weights_mb']:.0f}" if "weights_mb" in x else "-"
            print(f"| {name} | {x['accuracy']:.1%} | {lo:.1%} to {hi:.1%} | {x['macro_f1']:.3f} "
                  f"| {x['valid_label_rate']:.1%} | {mb} | {x['messages_per_second']:.1f} |")
    f = lambda n: r / f"{n}.predictions.jsonl"
    if f("lora").exists() and f("qlora").exists():
        d, lo, hi = paired_diff(rows(f("lora")), rows(f("qlora")))
        print(f"\nQLoRA minus LoRA: {d:+.2%} (95% CI {lo:+.2%} to {hi:+.2%})")
    if f("lora").exists():
        c = Counter((x["label"], x["prediction"]) for x in rows(f("lora"))
                    if x["label"] != x["prediction"])
        print("\nMost common LoRA mistakes (true -> predicted, of 40 each):")
        for (g, p), k in c.most_common(8):
            print(f"  {k:2d}  {g} -> {p}")


if __name__ == "__main__":
    main()
