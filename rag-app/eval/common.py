import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def load_questions(split=None):
    items = json.loads((HERE / "questions.json").read_text())
    return [q for q in items if split in (None, q["split"])]


def has_evidence(question, passage) -> bool:
    """A passage is relevant when it is from the labelled circular and holds the labelled wording."""
    return passage["doc"] == question["doc"] and squash(question["evidence"]) in squash(passage["text"])
