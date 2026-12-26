"""Load Banking77 and build leak-free train / validation / test splits."""
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def canonical(label: str) -> str:
    """One readable spelling per label: the source mixes case and trailing '?'."""
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [{"text": " ".join(r["text"].split()), "label": canonical(r["category"])}
                for r in csv.DictReader(f)]


def load_labels(data_dir=DATA):
    return sorted(canonical(c) for c in json.loads((Path(data_dir) / "categories.json").read_text()))


def load_splits(data_dir=DATA, val_per_label=8, seed=13):
    """The official test set is untouched. Training rows whose normalised text also
    appears in test are dropped, as are repeats inside train, so neither the test
    nor the validation score can be earned by memorising a duplicate."""
    data_dir = Path(data_dir)
    test = read_csv(data_dir / "test.csv")
    seen = {normalise(r["text"]) for r in test}
    by_label, dropped = defaultdict(list), 0
    for r in read_csv(data_dir / "train.csv"):
        key = normalise(r["text"])
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        by_label[r["label"]].append(r)
    rng = random.Random(seed)
    train, val = [], []
    for label in sorted(by_label):
        rows = by_label[label]
        rng.shuffle(rows)
        val += rows[:val_per_label]
        train += rows[val_per_label:]
    rng.shuffle(train)
    rng.shuffle(val)
    return {"train": train, "val": val, "test": test, "dropped_duplicates": dropped}
