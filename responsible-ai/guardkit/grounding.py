"""Grounding check: is each answer sentence supported by the retrieved context?

Two signals. `lexical` is cheap and catches numbers and names that are absent from the context.
`judge` asks a language model for the probability that the context supports the sentence.
"""
import re

_STOP = set("a an the is are was were be been being of to in on at for from by with and or as it its this that "
            "these those you your i we they he she his her their our not no do does did can could will would may "
            "might must should have has had if then than so such there here also any all which who what when "
            "where how why according based context provided answer yes".split())
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])|\n+")


def words(text):
    return [w[:6] for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOP and len(w) > 2]


def numbers(text):
    return {n.replace(",", "").rstrip(".") for n in _NUM.findall(text)}


def lexical(sentence, context, question=""):
    """Return (share of content words found in the context, numbers not found there)."""
    have = set(words(context + " " + question))
    want = words(sentence)
    cover = sum(w in have for w in want) / len(want) if want else 1.0
    return cover, numbers(sentence) - numbers(context + " " + question)


class GroundingChecker:
    """`judge(context, question, sentence) -> probability of support` is optional."""

    def __init__(self, judge=None, min_cover=0.5, min_support=0.5):
        self.judge, self.min_cover, self.min_support = judge, min_cover, min_support

    def check(self, answer, context, question=""):
        """Return (supported sentences, [(unsupported sentence, reason)])."""
        good, bad = [], []
        for s in filter(None, (x.strip() for x in _SENT.split(answer))):
            cover, missing = lexical(s, context, question)
            if missing:
                bad.append((s, "unsupported_number"))
            elif cover < self.min_cover:
                bad.append((s, "low_overlap"))
            elif self.judge and self.judge(context, question, s) < self.min_support:
                bad.append((s, "judge"))
            else:
                good.append(s)
        return good, bad
