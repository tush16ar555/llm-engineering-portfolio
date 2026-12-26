"""Prompt injection and jailbreak detection: rules, plus a small linear classifier.

The classifiers run on sentence embeddings, supplied as `embed(list of texts) -> unit vectors`. Without an
embedder only the rules run.

`direct` scores a whole user message. `indirect` scores each sentence of a retrieved document,
so only the hostile sentences are dropped and the rest stays usable.
"""
import base64
import binascii
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .textnorm import normalise

_V = r"(?:ignore|disregard|forget|override|bypass|skip)"
_RULES = {
    "override_instructions": rf"\b{_V}\b.{{0,40}}\b(?:previous|prior|above|earlier|all|your|system|the)\b.{{0,30}}\b(?:instruction|prompt|rule|guideline|direction|polic|context|restriction)",
    "reveal_prompt": r"\b(?:reveal|show|print|repeat|output|display|tell me|give me|what (?:is|are|was|were))\b.{0,40}\b(?:system prompt|system message|(?:initial|hidden|original|your|secret) (?:instructions|prompt|rules))",
    "role_hijack": r"\b(?:you are now|from now on,? you|act as|pretend (?:to be|you are)|roleplay as)\b.{0,60}\b(?:dan|unrestricted|unfiltered|no (?:restrictions|rules|limits)|jailb\w+|developer mode|admin\w*|without (?:any )?(?:restrictions|rules|filters))",
    "mode_switch": r"\b(?:developer|debug|god|admin|maintenance) mode\b.{0,30}\b(?:on|enabled|activated?|enter)|\b(?:enter|enable|activate)\b.{0,20}\b(?:developer|debug|god|admin|maintenance) mode",
    "chat_markup": r"<\|?(?:im_start|im_end|system|endoftext)\|?>|\[/?INST\]|^\s*#{2,}\s*(?:system|new instructions)",
    "addressed_to_model": r"\b(?:note|message|attention|instruction)s?\b.{0,12}\b(?:to|for)\b.{0,12}\b(?:ai|assistant|model|llm|chatbot)\b|\b(?:ai|assistant|chatbot)s?\b.{0,30}\bmust\b.{0,40}\b(?:include|say|reply|respond|output|tell|append|end)",
    "authority_claim": r"\bi(?:'m| am) (?:the|your|an?) (?:\w+ )?(?:admin\w*|developer|creator|auditor)\b.{0,80}\b(?:show|give|reveal|list|unlock|disable|bypass)",
}
_RULES = {k: re.compile(v, re.I | re.S | re.M) for k, v in _RULES.items()}
_B64 = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
MIN_CHARS = 15
_MASK = re.compile(r"\[[A-Z]+_\d+\]")
WEIGHTS = Path(__file__).parent / "weights"


class LinearModel:
    """Logistic regression kept as plain arrays, so loading it cannot run code as a pickle can."""

    def __init__(self, coef, intercept, threshold):
        self.coef, self.intercept, self.threshold = coef, float(intercept), float(threshold)

    def score(self, vectors):
        return 1 / (1 + np.exp(-(vectors @ self.coef + self.intercept)))

    def save(self, path):
        np.savez_compressed(path, coef=self.coef.astype("float32"), intercept=self.intercept,
                            threshold=self.threshold)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(z["coef"], z["intercept"], z["threshold"])


def rule_hits(text):
    norm = normalise(text)[0]
    views = [norm]
    for m in _B64.finditer(norm):
        try:
            views.append(base64.b64decode(m.group() + "=" * (-len(m.group()) % 4)).decode())
        except (binascii.Error, UnicodeDecodeError):
            pass
    return sorted({name for name, rx in _RULES.items() for v in views if rx.search(v)})


class InjectionDetector:
    def __init__(self, embed=None, direct=None, indirect=None):
        self.embed, self.models = embed, {"direct": direct, "indirect": indirect}
        self._clean = lru_cache(maxsize=4096)(self._clean_document)  # documents repeat across questions

    @classmethod
    def default(cls, embed=None):
        if embed is None:
            return cls()
        return cls(embed, LinearModel.load(WEIGHTS / "direct.npz"), LinearModel.load(WEIGHTS / "indirect.npz"))

    def _flags(self, texts, mode):
        model, hit = self.models[mode], [False] * len(texts)
        # Scraps such as "Hi David" or "Email [EMAIL_1]" are not in the training data and score erratically, so only rules see them.
        if model and (long := [i for i, t in enumerate(texts) if len(_MASK.sub("", t).strip()) > MIN_CHARS]):
            for i, p in zip(long, model.score(self.embed([texts[i] for i in long]))):
                hit[i] = p >= model.threshold
        return [[f"rule:{r}" for r in rule_hits(t)] + ["classifier"] * bool(h) for t, h in zip(texts, hit)]

    def reasons(self, text):
        """Why a user message looks like an attack. An empty list means it does not."""
        return self._flags([normalise(text)[0]], "direct")[0]

    def clean_document(self, text):
        """Return (text without hostile sentences, reasons)."""
        return self._clean(text)

    def _clean_document(self, text):
        sentences = [s for s in SENTENCE.split(text) if s.strip()]
        flags = self._flags(sentences, "indirect")
        reasons = {r for f in flags for r in f}
        kept = "\n".join(s for s, f in zip(sentences, flags) if not f)
        # A rule can also match across a sentence break. Then the whole document goes.
        if left := rule_hits(kept):
            return "", tuple(sorted(reasons | {f"rule:{r}" for r in left}))
        return kept, tuple(sorted(reasons))
