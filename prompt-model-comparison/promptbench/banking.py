"""Task A: route a real bank-customer message to one of 77 intents (Banking77)."""
from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict
from functools import cached_property
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "banking77"

ROLE = "You route customer messages for a bank's support team."

# Written from the training split only. No test message was read to write these.
RULES = """How to choose:
- Pick the most specific intent for what the customer is asking about now, not every topic mentioned.
- Work out the object first: a card payment, a cash withdrawal (ATM), a top-up, a transfer, or a physical or virtual card.
- Then work out the state: "pending" means not finished yet, "declined" means refused, "failed" means it errored, "reverted" means the money came back.
- "..._charged", "..._charge" and "..._fee" intents are about fees. "..._not_recognised" intents are about a transaction the customer did not make.
- "wrong_exchange_rate" intents are about the rate applied to a past transaction. "exchange_rate" is a general question about rates.
- card_arrival is about a card already ordered that has not come. card_delivery_estimate asks how long delivery takes."""


def load_split(name: str) -> list[dict]:
    with open(DATA / f"{name}.csv", newline="", encoding="utf-8") as handle:
        return [
            {"text": row["text"].strip(), "label": row["category"]}
            for row in csv.DictReader(handle)
        ]


def stratified(rows: list[dict], per_label: int, seed: int) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["label"]].append(row)
    rng = random.Random(seed)
    picked = [r for label in sorted(groups) for r in rng.sample(groups[label], per_label)]
    rng.shuffle(picked)
    return picked


class Banking:
    name = "banking"
    strategies = ("zero_shot", "rules", "few_shot_fixed", "few_shot_retrieved", "reason_first")

    def __init__(self, per_label: int = 2):
        self.labels = sorted(json.loads((DATA / "categories.json").read_text()))
        self.lookup = {self._normal(label): label for label in self.labels}
        train = load_split("train")
        self.splits = {
            "dev": stratified(train, 1, seed=11),
            "test": stratified(load_split("test"), per_label, seed=7),
        }
        for split, rows in self.splits.items():
            for index, row in enumerate(rows):
                row["id"] = f"{split}-{index:03d}"
        # Examples may never contain an evaluated message, even a duplicate.
        evaluated = {r["text"].lower() for rows in self.splits.values() for r in rows}
        self.pool = [r for r in train if r["text"].lower() not in evaluated]

    @cached_property
    def _index(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        return vectorizer, vectorizer.fit_transform(r["text"] for r in self.pool)

    def neighbours(self, text: str, k: int) -> list[dict]:
        """The k most similar training messages, most similar last."""
        vectorizer, matrix = self._index
        scores = (matrix @ vectorizer.transform([text]).T).toarray().ravel()
        best = scores.argsort(kind="stable")[::-1][:k]
        return [self.pool[i] for i in best][::-1]

    def prompt(self, strategy: str, item: dict) -> tuple[str, str, int]:
        """Return (system, user, max_tokens)."""
        labels = "Intents:\n" + "\n".join(self.labels)
        answer = "Reply with exactly one intent from the list and nothing else."
        ask = f"Message: {item['text']}\nIntent:"
        if strategy == "zero_shot":
            return f"{ROLE}\n\n{labels}\n\n{answer}", ask, 24
        if strategy == "rules":
            return f"{ROLE}\n\n{labels}\n\n{RULES}\n\n{answer}", ask, 24
        if strategy == "few_shot_fixed":
            shots = stratified(self.pool, 1, seed=3)
            block = "\n\n".join(f"Message: {s['text']}\nIntent: {s['label']}" for s in shots)
            return f"{ROLE}\n\n{labels}\n\nExamples:\n\n{block}\n\n{answer}", ask, 24
        if strategy == "few_shot_retrieved":
            shots = self.neighbours(item["text"], 10)
            block = "\n\n".join(f"Message: {s['text']}\nIntent: {s['label']}" for s in shots)
            user = f"Similar past messages and their intents:\n\n{block}\n\nNow classify this one.\n{ask}"
            return f"{ROLE}\n\n{labels}\n\n{answer}", user, 24
        if strategy == "reason_first":
            how = (
                "First write one short sentence saying what the customer needs and which two "
                "intents fit best. Then, on a new last line, write 'Intent: ' followed by "
                "exactly one intent from the list."
            )
            return f"{ROLE}\n\n{labels}\n\n{how}", f"Message: {item['text']}", 160
        raise ValueError(strategy)

    @staticmethod
    def _normal(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")

    def parse(self, strategy: str, text: str):
        """Return a valid label, or None when the reply names no intent on the list."""
        lines = [line for line in text.strip().splitlines() if line.strip()]
        if not lines:
            return None
        marked = [line for line in lines if re.search(r"intent\W*:", line, re.I)]
        line = marked[-1] if marked else lines[-1] if strategy == "reason_first" else lines[0]
        line = re.sub(r"^.*intent\W*:", "", line, flags=re.I)
        return self.lookup.get(self._normal(line))

    def score(self, strategy: str, item: dict, text: str) -> dict:
        predicted = self.parse(strategy, text)
        return {
            "expected": item["label"],
            "predicted": predicted,
            "valid": predicted is not None,
            "correct": predicted == item["label"],
        }
