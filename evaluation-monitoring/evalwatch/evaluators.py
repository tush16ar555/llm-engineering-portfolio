"""Evaluators. Each takes plain strings, so they work on any application's output.

Offline (need a reference): fact_match, retrieval_rank.
Online (need only question, context, answer): number_support, lexical_support, is_refusal, judge.
"""
from __future__ import annotations
import re

_WORDS = dict(zip("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen".split(), range(1, 16)))
_WORDS.update(twenty=20, thirty=30, sixty=60, ninety=90)
_STOP = set("a an the is are was be been to of in on for and or it that this with your you we i do does can will at by as from if not no yes any have has per after before when".split())
_REFUSAL = re.compile(r"(do(es)? not|don't|doesn't|not|n't) (have(?! to\b)|contain|know|find|mention|specif|provide|state|include|list|address)"
                      r"|no (information|mention|details)|not (mentioned|specified|provided|stated|available|covered|in the|included)"
                      r"|(cannot|can't|unable to) (answer|find|help|provide)", re.I)

def fact_match(answer: str, facts: list[list[str]]) -> bool:
    # Digit boundaries keep "5 day" from matching "15 days" and "2%" from matching "12%".
    found = lambda alt: re.search((r"(?<![\d.,])" if alt[0].isdigit() else "") + re.escape(alt) + (r"(?!\d)" if alt[-1].isdigit() else ""), answer, re.I)
    return all(any(found(alt) for alt in group) for group in facts)

def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL.search(answer))

def retrieval_rank(retrieved: list[str], relevant: str) -> int | None:
    return retrieved.index(relevant) + 1 if relevant in retrieved else None

def numbers(text: str) -> set[float]:
    found = {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", text) if n.strip(",.")}
    return found | {float(_WORDS[w]) for w in re.findall(r"[a-z]+", text.lower()) if w in _WORDS}

def number_support(context: str, answer: str) -> float:
    """Share of the numbers in the answer that also appear in the context. 1.0 when it has none."""
    n = numbers(answer) - {1.0}
    return len(n & numbers(context)) / len(n) if n else 1.0

def lexical_support(context: str, answer: str) -> float:
    stem = lambda t: {w[:5] for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in _STOP}
    a = stem(answer)
    return len(a & stem(context)) / len(a) if a else 1.0

JUDGE_PROMPT = """You check whether an answer is supported by reference text.

Reference text:
{context}

Question: {question}
Answer: {answer}

Is every claim in the answer directly stated in the reference text? A wrong number, a wrong name or an added detail means No. Reply with only Yes or No."""

def judge(model, question: str, context: str, answer: str) -> float:
    return model.p_yes(JUDGE_PROMPT.format(context=context, question=question, answer=answer))
